"""Render corrected SMA regression maps from the saved post-CV profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from .multicycle_multistep import ROOT


STUDY = ROOT / "evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1"
PROFILES = "failure_profiles.npz"
OLD_FIGURE = "failure_maps.png"
NEW_FIGURE = "failure_maps_corrected.png"
REPAIR_RECORD = "render_repair.json"
TIME_LATE_START = 0.60
CYCLE_SLOTS = {1: 1, 2: 3}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _plot(summary: dict, maps: dict[str, np.ndarray], target: Path) -> dict:
    expected = [
        ("parameter_1_fold_04", "Parameter 1", 4),
        ("parameter_1_fold_05", "Parameter 1", 5),
        ("parameter_2_fold_01", "Parameter 2", 1),
    ]
    rows_by_key = {
        f"{row['parameter_label'].lower().replace(' ', '_')}_fold_{row['fold']:02d}": row
        for row in summary["conditions"]
    }
    if set(maps) != {key for key, _, _ in expected}:
        raise ValueError(f"Unexpected profile keys: {sorted(maps)}")
    for key, _, _ in expected:
        if key not in rows_by_key:
            raise ValueError(f"Missing condition metadata for {key}")
        if maps[key].ndim != 3 or maps[key].shape[0] != 4:
            raise ValueError(f"Expected [four output slots, time, radius] for {key}; got {maps[key].shape}")
        if not np.isfinite(maps[key]).all():
            raise ValueError(f"Non-finite map values in {key}")

    all_values = np.concatenate([maps[key].ravel() for key, _, _ in expected])
    scale_limit = max(float(np.quantile(np.abs(all_values), 0.995)), 0.05)
    norm = TwoSlopeNorm(vmin=-scale_limit, vcenter=0.0, vmax=scale_limit)

    fig = plt.figure(figsize=(13.1, 9.5), facecolor="white")
    grid = fig.add_gridspec(
        nrows=3,
        ncols=3,
        width_ratios=(1.0, 1.0, 0.055),
        left=0.075,
        right=0.925,
        top=0.865,
        bottom=0.075,
        hspace=0.58,
        wspace=0.28,
    )
    extent = (0.0, 1.0, 0.0, 1.0)
    image = None
    for row_index, (key, parameter_label, fold) in enumerate(expected):
        metadata = rows_by_key[key]
        control = metadata["controls"]
        for col_index, cycle in enumerate((1, 2)):
            ax = fig.add_subplot(grid[row_index, col_index])
            slot = CYCLE_SLOTS[cycle]
            image = ax.imshow(
                maps[key][slot],
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap="RdBu_r",
                norm=norm,
                interpolation="nearest",
                rasterized=True,
            )
            ax.axhline(TIME_LATE_START, color="white", linestyle="--", linewidth=1.0, alpha=0.95)
            ax.set_title(
                f"{parameter_label} · fold {fold} · cycle {cycle}\n"
                f"R {control['radius_mm']:.0f} mm · wall {control['wall_thickness_um']:.0f} µm · "
                f"P {control['peak_pressure_MPa']:.3f} MPa · V {control['flush_volume_target_ratio']:.3f}",
                loc="left",
                fontsize=8.8,
                fontweight="semibold",
                pad=7,
            )
            ax.set_xlabel("Normalized radius")
            ax.set_ylabel("Normalized time")
            ax.tick_params(labelsize=8)
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)

    if image is None:
        raise RuntimeError("No map panels were rendered")
    colorbar_axis = fig.add_subplot(grid[:, 2])
    colorbar = fig.colorbar(image, cax=colorbar_axis, extend="both")
    colorbar.set_label("Candidate minus reference pointwise RMS error (K)", fontsize=8.5, labelpad=9)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.outline.set_visible(False)
    fig.suptitle(
        "SMA error change on regressed held-out conditions",
        x=0.075,
        y=0.965,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.075,
        0.925,
        "RMS over three saved seeds · red = larger candidate error · dashed line = normalized time 0.60 · "
        "same color scale across all panels",
        ha="left",
        va="top",
        fontsize=9,
        color="#4B5960",
    )
    fig.savefig(target, dpi=260, facecolor="white")
    plt.close(fig)
    return {"shared_symmetric_color_limit_K": scale_limit, "panel_count": 6}


def run(study: Path = STUDY) -> dict:
    study = Path(study).resolve()
    profile_path = study / PROFILES
    old_figure_path = study / OLD_FIGURE
    summary_path = study / "summary.json"
    source_script = ROOT / "examples/audit_hro_parameter_sma_failure_maps.py"
    target = study / NEW_FIGURE
    record = study / REPAIR_RECORD

    for path in (profile_path, old_figure_path, summary_path, source_script):
        if not path.is_file():
            raise FileNotFoundError(path)
    if target.exists() or record.exists():
        raise FileExistsError("Refusing to overwrite a corrected figure or render-repair record")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed_saved_sma_failure_map_audit":
        raise ValueError("Unexpected source audit status")
    if summary.get("fresh_training_branches") != 0 or summary.get("fresh_solver_calls") != 0:
        raise ValueError("Source audit unexpectedly used training or a physical solver")
    if summary.get("artifacts", {}).get(OLD_FIGURE) != _sha256(old_figure_path):
        raise ValueError("Preserved original figure does not match its recorded source hash")
    if summary.get("artifacts", {}).get(PROFILES) != _sha256(profile_path):
        raise ValueError("Saved map data does not match its recorded source hash")

    with np.load(profile_path, allow_pickle=False) as archive:
        maps = {key: archive[key] for key in archive.files}
    figure_details = _plot(summary, maps, target)

    result = {
        "status": "completed_corrected_sma_failure_map_render",
        "interpretation_scope": summary["interpretation_scope"],
        "source_summary_sha256": _sha256(summary_path),
        "source_profiles_sha256": _sha256(profile_path),
        "source_audit_script_sha256": _sha256(source_script),
        "preserved_original_figure": {
            "path": OLD_FIGURE,
            "sha256_before_and_after": _sha256(old_figure_path),
            "matches_original_audit_record": True,
        },
        "corrected_figure": {"path": NEW_FIGURE, "sha256": _sha256(target)},
        "corrected_plot_script": {
            "path": Path(__file__).relative_to(ROOT).as_posix(),
            "sha256": _sha256(Path(__file__)),
        },
        "cycle_to_array_slot_mapping": [
            {"cycle": cycle, "array_slot_zero_based": slot}
            for cycle, slot in CYCLE_SLOTS.items()
        ],
        "array_layout": "output_slot × normalized_time × normalized_radius",
        "figure_details": figure_details,
        "rendered_from_saved_profiles_only": True,
        "new_model_inference": 0,
        "fresh_training_branches": 0,
        "fresh_solver_calls": 0,
        "original_artifacts_overwritten": False,
    }
    _write_json(record, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

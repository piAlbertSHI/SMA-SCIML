"""Replay saved SMA readouts and map errors for regressed condition folds."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import hro_parameter1_stage4_sma_adapter_screen as adapter
from .hro_parameter_sma_condition_cv import (
    DEFAULT_OUTPUT as CV_STUDY,
    GROUPS,
    SEEDS,
    _apply_saved_adapter,
    _id_hash,
    _load_data,
    _subset,
)
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


EXPERIMENT = "hro_parameter_sma_failure_maps_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT
FAILURE_MAP_FILE = "failure_maps.png"
PROFILE_FILE = "failure_profiles.npz"
LATE_START = 0.60
RADIUS_BINS = ((0.0, 0.25), (0.25, 0.80), (0.80, 1.000001))


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _artifact_hashes(output: Path) -> dict[str, str]:
    return {path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*")) if path.is_file() and path.name != "summary.json"}


def _controls_by_case(ids: list[str], arrays: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    control = arrays["control"].numpy()
    return {
        case_id: {
            "radius_mm": float(control[i, 0] * 1000.0),
            "wall_thickness_um": float(control[i, 1] * 1e6),
            "peak_pressure_MPa": float(control[i, 2] / 1e6),
            "flush_volume_target_ratio": float(control[i, 3]),
        }
        for i, case_id in enumerate(ids)
    }


def _rmse(error: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        error = error[..., mask, :]
    return float(np.sqrt(np.mean(np.square(error))))


def _profile(delta_rmse: np.ndarray) -> dict:
    if delta_rmse.ndim != 2:
        raise ValueError(f"Expected time-by-radius delta map; got {delta_rmse.shape}")
    time = np.linspace(0.0, 1.0, delta_rmse.shape[0])
    radius = np.linspace(0.0, 1.0, delta_rmse.shape[1])
    late = time >= LATE_START
    profiles = {}
    for label, mask in (("center", (radius >= 0.0) & (radius < 0.25)),
                        ("middle", (radius >= 0.25) & (radius < 0.80)),
                        ("outer", radius >= 0.80)):
        if not mask.any():
            continue
        local = delta_rmse[:, mask]
        late_local = local[late]
        profiles[label] = {
            "late_mean_delta_rmse_K": float(late_local.mean()),
            "late_worse_cell_fraction": float(np.mean(late_local > 0.0)),
            "early_mid_mean_delta_rmse_K": float(local[~late].mean()),
            "early_mid_worse_cell_fraction": float(np.mean(local[~late] > 0.0)),
        }
    return {
        "late_mean_delta_rmse_K": float(delta_rmse[late].mean()),
        "late_worse_cell_fraction": float(np.mean(delta_rmse[late] > 0.0)),
        "future_mean_delta_rmse_K": float(delta_rmse[1:].mean()),
        "future_worse_cell_fraction": float(np.mean(delta_rmse[1:] > 0.0)),
        "mean_delta_rmse_by_radius_region": profiles,
    }


def _plot(rows: list[dict], map_values: dict[str, np.ndarray], target: Path) -> None:
    all_values = np.concatenate([value.ravel() for value in map_values.values()])
    limit = max(float(np.quantile(np.abs(all_values), 0.98)), 0.05)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    fig, axes = plt.subplots(len(rows), 2, figsize=(11.6, 10.2), sharex=True, sharey=True)
    if len(rows) == 1:
        axes = np.asarray([axes])
    extent = (0.0, 1.0, 0.0, 1.0)
    last = None
    for row_index, row in enumerate(rows):
        key = f"{row['parameter_label'].lower().replace(' ', '_')}_fold_{row['fold']:02d}"
        controls = row["controls"]
        for col, cycle in enumerate((1, 2)):
            ax = axes[row_index, col]
            values = map_values[key][cycle - 1]
            last = ax.imshow(values, origin="lower", aspect="auto", extent=extent,
                             cmap="RdBu_r", norm=norm, interpolation="nearest",
                             rasterized=True)
            ax.axhline(LATE_START, color="white", linestyle="--", linewidth=1.0, alpha=0.95)
            ax.set_title(
                f"{row['parameter_label']} · fold {row['fold']} · cycle {cycle}\n"
                f"R {controls['radius_mm']:.0f} mm · t {controls['wall_thickness_um']:.0f} µm · "
                f"P {controls['peak_pressure_MPa']:.3f} MPa · V {controls['flush_volume_target_ratio']:.3f}",
                loc="left", fontsize=9.0, fontweight="semibold", pad=7,
            )
            ax.set_ylabel("Normalized time")
            ax.set_xlabel("Normalized radius")
            ax.tick_params(labelsize=8)
    fig.suptitle("SMA error change on regressed held-out conditions",
                 x=0.07, y=0.99, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.07, 0.955,
             "RMS error over three saved seeds · candidate minus reference (K) · red = worse · dashed line = normalized time 0.60",
             ha="left", va="top", fontsize=8.8, color="#4B5960")
    colorbar = fig.colorbar(last, ax=axes, fraction=0.025, pad=0.025, shrink=0.88)
    colorbar.set_label("Change in pointwise RMS error (K)", fontsize=8.5)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.outline.set_visible(False)
    fig.tight_layout(rect=(0.035, 0.025, 0.94, 0.93), h_pad=1.1, w_pad=0.8)
    fig.savefig(target, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(output: Path = DEFAULT_OUTPUT, study: Path = CV_STUDY) -> dict:
    output, study = Path(output).resolve(), Path(study).resolve()
    if output.exists():
        raise FileExistsError(f"Preserving existing failure-map audit: {output}")
    summary = json.loads((study / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((study / "protocol.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed_parameter_sma_condition_cv" or summary["final_candidate"]["fitted"]:
        raise ValueError("Expected the completed cross-validation with no all-condition candidate fit")
    if summary["fresh_solver_calls"] != 0 or protocol["data_policy"]["fresh_backbone_training"] != 0:
        raise ValueError("Unexpected training or physical-solver activity in the source study")

    arrays, by_group, ids, archive = _load_data()
    control_map = _controls_by_case(ids, arrays)
    field_truth = arrays["fields"].numpy()
    times = np.linspace(0.0, 1.0, field_truth.shape[3])
    late_mask = times >= LATE_START
    rows, map_values, metrics = [], {}, {}
    started = time.perf_counter()
    torch.set_num_threads(1)

    with threadpool_limits(limits=1):
        for label in GROUPS:
            late_changes = summary["aggregate"][label]["metrics"]["c2s4_sma_late_K"]["fold_relative_changes"]
            group_ids = by_group[label]
            for fold, heldout_id in enumerate(group_ids, start=1):
                if late_changes[fold - 1] <= 0.0:
                    continue
                key = f"{label.lower().replace(' ', '_')}_fold_{fold:02d}"
                case_arrays = _subset(arrays, ids, [heldout_id])
                truth = case_arrays["fields"].numpy()[0, :, 0]
                reference_errors, candidate_errors = [], []
                for seed in SEEDS:
                    source_path = adapter._source_path(seed)
                    source_model = HierarchicalStateOperator.load(source_path)
                    candidate_model = _apply_saved_adapter(
                        label, seed,
                        study / "cross_validation" / key.split("_fold_")[0] / f"fold_{fold:02d}"
                        / f"seed_{seed}" / "adapter_weights.pt",
                    )
                    reference = adapter._prediction(source_model, case_arrays, [heldout_id])
                    candidate = adapter._prediction(candidate_model, case_arrays, [heldout_id])
                    reference_errors.append(reference["fields"][0, :, 0] - truth)
                    candidate_errors.append(candidate["fields"][0, :, 0] - truth)

                reference_errors = np.asarray(reference_errors, dtype=float)
                candidate_errors = np.asarray(candidate_errors, dtype=float)
                reference_point_rmse = np.sqrt(np.mean(np.square(reference_errors), axis=0))
                candidate_point_rmse = np.sqrt(np.mean(np.square(candidate_errors), axis=0))
                delta = candidate_point_rmse - reference_point_rmse
                map_values[key] = delta
                row_metrics = {}
                for cycle, slot in ((1, 1), (2, 3)):
                    base_error = reference_errors[:, slot]
                    candidate_error = candidate_errors[:, slot]
                    base_future, candidate_future = _rmse(base_error[:, 1:]), _rmse(candidate_error[:, 1:])
                    base_late, candidate_late = _rmse(base_error, late_mask), _rmse(candidate_error, late_mask)
                    row_metrics[f"cycle_{cycle}"] = {
                        "reference_full_sma_rmse_K": base_future,
                        "candidate_full_sma_rmse_K": candidate_future,
                        "full_sma_relative_change": candidate_future / base_future - 1.0,
                        "reference_late_sma_rmse_K": base_late,
                        "candidate_late_sma_rmse_K": candidate_late,
                        "late_sma_relative_change": candidate_late / base_late - 1.0,
                        "spatiotemporal_error_change": _profile(delta[slot]),
                    }
                rows.append({
                    "parameter_label": label,
                    "fold": fold,
                    "heldout_condition_sha256": _id_hash(heldout_id),
                    "controls": control_map[heldout_id],
                })
                metrics[key] = row_metrics

    output.mkdir(parents=True)
    np.savez_compressed(output / PROFILE_FILE, **map_values)
    _plot(rows, map_values, output / FAILURE_MAP_FILE)
    result = {
        "status": "completed_saved_sma_failure_map_audit",
        "experiment": EXPERIMENT,
        "interpretation_scope": "Post-CV residual diagnosis on already inspected held-out conditions; descriptive only, not an independent test or a model-selection gate.",
        "source_study": str(study),
        "source_study_summary_sha256": sha(study / "summary.json"),
        "source_cv_protocol_sha256": sha(study / "protocol.json"),
        "source_archived_data_sha256": archive["hashes"],
        "fresh_training_branches": 0,
        "fresh_solver_calls": 0,
        "independent_test_performed": False,
        "conditions": rows,
        "metrics": metrics,
        "time_radius_conventions": {
            "normalized_time_grid": [float(value) for value in times],
            "late_time_start_inclusive": LATE_START,
            "normalized_radius_grid": [0.0, 1.0],
            "pointwise_rms": "Square root of the mean squared prediction error across the three saved seeds at each cycle-time-radius point.",
            "delta_sign": "candidate pointwise RMS minus reference pointwise RMS; positive values indicate larger candidate error.",
            "radius_bins": [[low, high] for low, high in RADIUS_BINS],
        },
        "wall_seconds": float(time.perf_counter() - started),
        "source_code_sha256": sha(Path(__file__)),
    }
    result["artifacts"] = _artifact_hashes(output)
    _write_json(output / "summary.json", result)
    return {"status": result["status"], "condition_count": len(rows),
            "fresh_training_branches": 0, "fresh_solver_calls": 0,
            "wall_seconds": result["wall_seconds"], "output": str(output)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

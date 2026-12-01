"""Localize Parameter 1/2 time-gated HTF error changes on internal validation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm

from . import hro_parameter_time_gate_head_bank as screen
from .hro_internal_validation import VALIDATION_CASE_IDS, _case_subset
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


OUTPUT = screen.DEFAULT_OUTPUT / "diagnostics"
GROUP_BRANCH = {
    "Parameter 1": "parameter_1_time_gated",
    "Parameter 2": "parameter_2_time_gated",
}
RADIAL_BINS = {
    "center_r_over_R_le_0.33": (lambda r: r <= 1.0 / 3.0),
    "middle_0.33_lt_r_over_R_lt_0.80": (lambda r: (r > 1.0 / 3.0) & (r < 0.80)),
    "outer_r_over_R_ge_0.80": (lambda r: r >= 0.80),
}
TIME_BINS = {
    "early_t_over_T_le_0.20": (lambda t: (t > 0.0) & (t <= 0.20)),
    "mid_0.20_lt_t_over_T_le_0.60": (lambda t: (t > 0.20) & (t <= 0.60)),
    "late_t_over_T_ge_0.60": (lambda t: t >= 0.60),
}


def _prediction(model: HierarchicalStateOperator, arrays: dict, ids: list[str], *, material: bool) -> dict[str, np.ndarray]:
    return screen._predict(model, arrays, ids, material=material)


def run(output: Path = OUTPUT) -> dict:
    output = Path(output).resolve()
    study_root = screen.DEFAULT_OUTPUT.resolve()
    if not study_root.is_dir():
        raise FileNotFoundError(f"Missing completed screen: {study_root}")
    protocol = json.loads((study_root / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((study_root / "summary.json").read_text(encoding="utf-8"))
    if protocol.get("test_cases_read") or summary.get("test_cases_read"):
        raise ValueError("Historical test cases must remain excluded from this diagnostic")
    if output.exists():
        raise FileExistsError("Use a new diagnostic output directory")
    arrays, all_ids, data_hashes = training_data()
    if data_hashes != protocol["data_sha256"]:
        raise ValueError("The current training snapshot does not match the screened data")
    ids = list(VALIDATION_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, ids)
    times = np.linspace(0.0, 1.0, 50)
    positions = np.linspace(0.0, 1.0, 101)
    mean_maps: dict[str, np.ndarray] = {}
    seed_maps: dict[str, list[np.ndarray]] = {label: [] for label in screen.GROUPS}
    source_hashes = {}
    per_seed: dict[str, dict] = {label: {} for label in screen.GROUPS}

    for seed in screen.SEEDS:
        joint_path = screen._sma_path(seed)
        joint = HierarchicalStateOperator.load(joint_path)
        reference = _prediction(joint, validation_arrays, ids, material=True)
        source_hashes[f"joint_sma_s{seed}"] = sha(joint_path)
        for label, branch in GROUP_BRANCH.items():
            adapter_path = study_root / branch / f"s{seed}/model.pt"
            adapter = HierarchicalStateOperator.load(adapter_path)
            candidate = _prediction(adapter, validation_arrays, ids, material=False)
            sample = next(i for i, case_id in enumerate(ids) if screen._parameter_label(case_id) == label)
            truth = arrays["fields"].numpy()[all_ids.index(ids[sample]), 3, 1]
            ref_field = reference["fields"][sample, 3, 1]
            candidate_field = candidate["fields"][sample, 3, 1]
            delta = np.abs(candidate_field - truth) - np.abs(ref_field - truth)
            seed_maps[label].append(delta)
            source_hashes[f"{branch}_s{seed}"] = sha(adapter_path)
            per_seed[label][str(seed)] = {
                "validation_case_id_sha256": sha_text(ids[sample]),
                "c2s4_late_mean_signed_abs_error_change_K": float(delta[times >= 0.60].mean()),
                "c2s4_late_rmse_reference_K": float(np.sqrt(np.mean(np.square(ref_field[times >= 0.60] - truth[times >= 0.60])))),
                "c2s4_late_rmse_candidate_K": float(np.sqrt(np.mean(np.square(candidate_field[times >= 0.60] - truth[times >= 0.60])))),
                "time_by_radius_mean_abs_error_change_K": {},
            }
            for time_name, time_selector in TIME_BINS.items():
                for radial_name, radial_selector in RADIAL_BINS.items():
                    mask = time_selector(times)[:, None] & radial_selector(positions)[None, :]
                    per_seed[label][str(seed)]["time_by_radius_mean_abs_error_change_K"][f"{time_name}|{radial_name}"] = float(delta[mask].mean()) if mask.any() else None

    output.mkdir(parents=True)
    for label in screen.GROUPS:
        mean_maps[label] = np.mean(np.stack(seed_maps[label]), axis=0)
    diagnostics = {
        "status": "completed_parameter_time_gate_error_localization",
        "source_screen": study_root.relative_to(screen.ROOT).as_posix(),
        "source_protocol_sha256": sha(study_root / "protocol.json"),
        "source_summary_sha256": sha(study_root / "summary.json"),
        "data_sha256": data_hashes,
        "source_checkpoint_sha256": source_hashes,
        "parameter_labels": list(screen.GROUPS),
        "case_counts": {label: 1 for label in screen.GROUPS},
        "mean_map_definition": "mean over three seeds of abs(candidate c2s4 HTF error) minus abs(joint-SMA reference c2s4 HTF error); negative is improvement",
        "per_seed": per_seed,
        "mean_time_by_radius_change_K": {},
        "historical_test_cases_read": False,
        "plot_color_scale": "symmetric around zero; limits use the pooled 98th percentile of absolute map values, so more extreme values are clipped",
        "selection_limit": "Descriptive localization on the same one-case-per-group internal validation split used in the screen; it is not independent transfer validation.",
        "source_code_sha256": sha(Path(__file__).resolve()),
    }
    for label, field in mean_maps.items():
        diagnostics["mean_time_by_radius_change_K"][label] = {}
        for time_name, time_selector in TIME_BINS.items():
            for radial_name, radial_selector in RADIAL_BINS.items():
                mask = time_selector(times)[:, None] & radial_selector(positions)[None, :]
                diagnostics["mean_time_by_radius_change_K"][label][f"{time_name}|{radial_name}"] = float(field[mask].mean()) if mask.any() else None
    write_json(output / "diagnostics.json", diagnostics)
    _plot(mean_maps, output / "c2s4_htf_error_change.png", times, positions)
    summary["artifacts"].update({
        (output / "diagnostics.json").relative_to(study_root).as_posix(): sha(output / "diagnostics.json"),
        (output / "c2s4_htf_error_change.png").relative_to(study_root).as_posix(): sha(output / "c2s4_htf_error_change.png"),
    })
    summary["diagnostics"] = "diagnostics/diagnostics.json"
    summary["diagnostic_figure"] = "diagnostics/c2s4_htf_error_change.png"
    write_json(study_root / "summary.json", summary)
    return {"status": diagnostics["status"], "figure": (output / "c2s4_htf_error_change.png").relative_to(screen.ROOT).as_posix(),
            "parameter_labels": list(screen.GROUPS), "seeds": list(screen.SEEDS),
            "historical_test_cases_read": False}


def sha_text(value: str) -> str:
    import hashlib
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _plot(mean_maps: dict[str, np.ndarray], path: Path, times: np.ndarray, positions: np.ndarray) -> None:
    bound = max(float(np.quantile(np.abs(value), 0.98)) for value in mean_maps.values())
    bound = max(bound, 1e-6)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True, constrained_layout=True)
    image = None
    for axis, label in zip(axes, screen.GROUPS):
        image = axis.imshow(mean_maps[label], origin="lower", aspect="auto", extent=(0, 1, 0, 1),
                            cmap="RdBu_r", norm=norm, interpolation="nearest")
        axis.set_title(f"{label} · three-seed mean")
        axis.set_xlabel("Normalized radius, r/R")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(False)
    axes[0].set_ylabel("Normalized time, t/T")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.94, pad=0.02)
    colorbar.set_label("Change in absolute HTF error (K)\nnegative = improvement")
    fig.suptitle("Cycle 2, stage 4 · routed time-gated readout vs joint SMA reference", fontsize=12)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    print(json.dumps(run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

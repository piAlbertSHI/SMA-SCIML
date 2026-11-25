"""Calibrate descriptive HRO ensemble intervals on the internal split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import data
from .hro_internal_validation import VALIDATION_CASE_IDS, _case_subset
from .audit_hro_ensemble_uncertainty import _ensemble_output, _sealed_prediction
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v13.hro_ensemble import HROEnsemble
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp6_hro_conformal_20261126"
SEEDS = (20261121, 20261122, 20261123)
CANDIDATE = "fluid_separated_balanced"
NOMINAL = 0.90


def _quantile_higher(values: np.ndarray, coverage: float) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    if len(values) == 0:
        raise ValueError("conformal calibration has no residuals")
    rank = int(np.ceil((len(values) + 1) * coverage)) - 1
    return float(values[min(max(rank, 0), len(values) - 1)])


def _interval_metrics(error: np.ndarray, spread: np.ndarray, multiplier: float) -> dict[str, object]:
    width = multiplier * spread
    return {
        "coverage": float(np.mean(np.abs(error) <= width)),
        "mean_half_width": float(np.mean(width)),
        "max_half_width": float(np.max(width)),
        "element_count": int(error.size),
    }


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new HRO conformal audit directory")
    arrays, all_ids, training_hashes = training_data()
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    d, provenance = data()
    paths = [source / CANDIDATE / f"s{seed}" / "model.pt" for seed in SEEDS]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("HRO ensemble checkpoints are incomplete")
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        ensemble = HROEnsemble.load(paths)
        internal_prediction = _ensemble_output(ensemble, validation_arrays)
        internal_state_error = internal_prediction["states"] - validation_arrays["states"].numpy()
        internal_field_error = internal_prediction["fields"][:, :, :, 1:, :] - validation_arrays["fields"].numpy()[:, :, :, 1:, :]
        internal_state_ratio = np.abs(internal_state_error) / np.maximum(internal_prediction["states_std"], 1e-12)
        internal_field_ratio = np.abs(internal_field_error) / np.maximum(internal_prediction["fields_std"][:, :, :, 1:, :], 1e-12)
        state_multiplier = _quantile_higher(internal_state_ratio, NOMINAL)
        field_multiplier = _quantile_higher(internal_field_ratio, NOMINAL)
        sealed = _sealed_prediction(ensemble, d)
    test_rows = []
    for index in np.flatnonzero(d["split"] == "test"):
        state_use = np.flatnonzero(d["case_index"] == index)
        state_error = np.stack([
            sealed["state_mean"][(int(index), int(cycle), int(stage))]
            for cycle, stage in zip(d["cycle"][state_use], d["stage"][state_use])
        ]) - d["after"][state_use]
        state_spread = np.stack([
            sealed["state_std"][(int(index), int(cycle), int(stage))]
            for cycle, stage in zip(d["cycle"][state_use], d["stage"][state_use])
        ])
        field_use = np.flatnonzero(d["field_case_index"] == index)
        field_error = np.stack([
            sealed["field_mean"][(int(index), int(cycle), int(stage))]
            for cycle, stage in zip(d["field_cycle"][field_use], d["field_stage"][field_use])
        ])[:, :, 1:, :] - d["field_truth"][field_use][:, :, 1:, :]
        field_spread = np.stack([
            sealed["field_std"][(int(index), int(cycle), int(stage))]
            for cycle, stage in zip(d["field_cycle"][field_use], d["field_stage"][field_use])
        ])[:, :, 1:, :]
        test_rows.append({
            "case_id": str(d["case_ids"][index]),
            "material": "recAS" if "_recas_" in str(d["case_ids"][index]).lower() else "recA",
            "state": _interval_metrics(state_error, state_spread, state_multiplier),
            "field": _interval_metrics(field_error, field_spread, field_multiplier),
        })
    report = {
        "status": "completed_wp6_hro_conformal_diagnostic",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_summary_sha256": sha(source / "summary.json"),
        "checkpoint_sha256": {str(seed): sha(path) for seed, path in zip(SEEDS, paths)},
        "training_data_sha256": training_hashes,
        "state_snapshot_sha256": provenance["snapshot_sha256"],
        "internal_validation_case_ids": list(VALIDATION_CASE_IDS),
        "sealed_test_case_count": len(test_rows),
        "nominal_coverage": NOMINAL,
        "calibration": {
            "case_count": len(VALIDATION_CASE_IDS),
            "state_multiplier": state_multiplier,
            "field_multiplier": field_multiplier,
            "state_ratio_quantile_input_count": int(internal_state_ratio.size),
            "field_ratio_quantile_input_count": int(internal_field_ratio.size),
        },
        "sealed_test": {
            "rows": test_rows,
            "state_mean_coverage": float(np.mean([row["state"]["coverage"] for row in test_rows])),
            "field_mean_coverage": float(np.mean([row["field"]["coverage"] for row in test_rows])),
            "state_mean_half_width": float(np.mean([row["state"]["mean_half_width"] for row in test_rows])),
            "field_mean_half_width": float(np.mean([row["field"]["mean_half_width"] for row in test_rows])),
        },
        "acceptance": {
            "independent_calibration_established": False,
            "engineering_acceptance_allowed": False,
            "reason": "Calibration uses two internal historical cases and the ensemble members are trained on the same historical domain. The interval is a finite-sample descriptive diagnostic.",
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "state_multiplier": state_multiplier,
        "field_multiplier": field_multiplier,
        "state_mean_coverage": report["sealed_test"]["state_mean_coverage"],
        "field_mean_coverage": report["sealed_test"]["field_mean_coverage"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    report = json.loads((Path(output).resolve() / "audit.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_wp6_hro_conformal_diagnostic":
        raise ValueError("unexpected HRO conformal status")
    if report["calibration"]["case_count"] != 2 or report["sealed_test_case_count"] != 4:
        raise ValueError("unexpected HRO conformal cohort counts")
    if report["acceptance"]["engineering_acceptance_allowed"]:
        raise ValueError("HRO conformal diagnostic cannot authorize engineering acceptance")
    return {
        "status": "verified_wp6_hro_conformal_diagnostic",
        "state_multiplier": report["calibration"]["state_multiplier"],
        "field_multiplier": report["calibration"]["field_multiplier"],
        "state_mean_coverage": report["sealed_test"]["state_mean_coverage"],
        "field_mean_coverage": report["sealed_test"]["field_mean_coverage"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

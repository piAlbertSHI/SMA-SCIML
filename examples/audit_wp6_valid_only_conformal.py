"""Audit conformal intervals after excluding reconciled invalid scalar cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, write
from SciML.models.v12.learning_ensemble import calibrated_intervals
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp6_valid_only_conformal_20261126"
DEFAULT_LABELS = ROOT / "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json"


def _interval(
    targets: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    target_scale: np.ndarray,
    calibration_mask: np.ndarray,
    evaluation_mask: np.ndarray,
) -> dict[str, object]:
    info, width = calibrated_intervals(
        targets[calibration_mask],
        mean[calibration_mask],
        std[calibration_mask],
        targets[evaluation_mask],
        mean[evaluation_mask],
        std[evaluation_mask],
        target_scale,
        0.90,
    )
    return {
        **info,
        "calibration_count": int(calibration_mask.sum()),
        "evaluation_count": int(evaluation_mask.sum()),
        "finite_interval_available": width is not None,
        "mean_full_width": None if width is None else (2.0 * width).mean(axis=0).tolist(),
    }


def run(output: Path = DEFAULT_OUTPUT, labels_path: Path = DEFAULT_LABELS) -> dict[str, object]:
    output = Path(output).resolve()
    labels_path = Path(labels_path).resolve()
    if output.exists():
        raise FileExistsError("use a new WP6 valid-only conformal audit directory")
    with np.load(ROOT / "data/uq_predictions.npz", allow_pickle=False) as uq, np.load(ROOT / "data/scalar63.npz", allow_pickle=False) as scalar:
        case_ids = scalar["case_ids"].astype(str)
        targets = scalar["y"].astype(float)
        split = scalar["split"].astype(str)
        members = uq["member_predictions"].astype(float)
        if not np.array_equal(case_ids, uq["case_ids"].astype(str)):
            raise ValueError("UQ and scalar snapshots use different case order")
    labels_report = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = {str(row["case_id"]): str(row["failure_label"]) for row in labels_report["all_case_labels"]}
    valid = np.asarray([labels[case_id] == "valid_physics_case" for case_id in case_ids])
    mean = members.mean(axis=0)
    std = members.std(axis=0, ddof=1)
    valid_train = (split == "train") & valid
    target_scale = np.maximum(targets[valid_train].std(axis=0), 1e-12)
    records = {
        "all_calibration_to_all_test": _interval(targets, mean, std, np.maximum(targets[split == "train"].std(axis=0), 1e-12), split == "calibration", split == "test"),
        "valid_calibration_to_valid_test": _interval(targets, mean, std, target_scale, (split == "calibration") & valid, (split == "test") & valid),
        "valid_calibration_to_all_test": _interval(targets, mean, std, target_scale, (split == "calibration") & valid, split == "test"),
    }
    report = {
        "status": "completed_wp6_valid_only_conformal_audit",
        "nominal_coverage": 0.90,
        "source_snapshots": {
            "data/uq_predictions.npz": sha(ROOT / "data/uq_predictions.npz"),
            "data/scalar63.npz": sha(ROOT / "data/scalar63.npz"),
            "failure_labels": str(labels_path.relative_to(ROOT)).replace("\\", "/"),
            "failure_labels_sha256": sha(labels_path),
        },
        "valid_case_count": int(valid.sum()),
        "invalid_case_count": int((~valid).sum()),
        "invalid_counts_by_split": {
            name: int(((split == name) & ~valid).sum()) for name in ("train", "calibration", "test")
        },
        "records": records,
        "independent_calibration_established": False,
        "engineering_acceptance_allowed": False,
        "interpretation": "Valid-only conformal intervals are a historical split diagnostic. Removing reconciled invalid cases changes the calibration population but does not provide independent calibration, unseen-domain validation or an engineering uncertainty guarantee.",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "valid_case_count": report["valid_case_count"],
        "invalid_case_count": report["invalid_case_count"],
        "engineering_acceptance_allowed": False,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.labels), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

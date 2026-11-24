"""Audit conformal interval transfer across the archived material split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from SciML.models.v12.learning_ensemble import calibrated_intervals


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new WP6 calibration-audit directory: {output}")
    uq = np.load("data/uq_predictions.npz", allow_pickle=False)
    scalar = np.load("data/scalar63.npz", allow_pickle=False)
    ids = scalar["case_ids"].astype(str)
    targets = scalar["y"].astype(float)
    split = scalar["split"].astype(str)
    members = uq["member_predictions"].astype(float)
    if not np.array_equal(ids, uq["case_ids"].astype(str)):
        raise ValueError("UQ and scalar snapshots use different case order")
    mean = members.mean(axis=0)
    std = members.std(axis=0, ddof=1)
    target_scale = targets[split == "train"].std(axis=0)
    target_scale = np.maximum(target_scale, 1e-12)
    recas = np.array(["_recas_" in case_id.lower() for case_id in ids])
    reca = ~recas

    def interval(calibration_mask: np.ndarray, evaluation_mask: np.ndarray) -> dict[str, object]:
        info, width = calibrated_intervals(
            targets[calibration_mask],
            mean[calibration_mask],
            std[calibration_mask],
            targets[evaluation_mask],
            mean[evaluation_mask],
            std[evaluation_mask],
            target_scale,
            0.9,
        )
        return {
            **info,
            "calibration_material_counts": {
                "recA": int((calibration_mask & reca).sum()),
                "recAs": int((calibration_mask & recas).sum()),
            },
            "evaluation_material_counts": {
                "recA": int((evaluation_mask & reca).sum()),
                "recAs": int((evaluation_mask & recas).sum()),
            },
            "mean_full_width": None if width is None else (2 * width).mean(axis=0).tolist(),
        }

    records = {
        "all_calibration_to_id_test": interval(split == "calibration", split == "test"),
        "recA_calibration_to_recA_test": interval((split == "calibration") & reca, (split == "test") & reca),
        "recA_calibration_to_all_recAs": interval((split == "calibration") & reca, recas),
        "recAs_calibration_to_all_recAs": interval((split == "calibration") & recas, recas),
    }
    report = {
        "status": "completed_wp6_cross_material_conformal_audit",
        "nominal_coverage": 0.9,
        "source_snapshots": {
            "data/uq_predictions.npz": "existing_saved_ensemble_predictions",
            "data/scalar63.npz": "existing_scalar_targets_and_split",
        },
        "target_scale_fit_role": "scalar63 train split only",
        "records": records,
        "interpretation": "Cross-material coverage is a descriptive transfer audit. The recA calibration to recAs evaluation is not an independent calibration guarantee, and the one-case recAs calibration is finite-sample limited.",
        "independent_calibration_established": False,
        "new_design_solver_confirmation": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

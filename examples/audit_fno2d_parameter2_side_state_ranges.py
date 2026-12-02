"""Audit fold-local ranges of FNO2D causal side-state inputs for Parameter 2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from SciML.models.v11.spatiotemporal_operator import SIDE_INPUT_KEYS
from examples import fno2d_training_role_case_cv as fno
from examples.audit_fno2d_parameter2_input_range import (
    FNO_STUDY,
    _read_json,
    _sha256,
    _write_json,
)
from examples.operator_training_cohort_case_cv import _folds, _load_training_only


ROOT = Path(__file__).resolve().parents[1]
INPUT_AUDIT = ROOT / "evidence/local_studies/fno2d_parameter2_input_range_20261202_r2"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_parameter2_side_state_ranges_20261202_r2"
SIDE_FEATURE_START = 10


def _hash_json(path: Path) -> str:
    return _sha256(path)


def _calculate(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    feature_matrix = np.asarray(data["conditions"], dtype=np.float64)
    if feature_matrix.ndim != 2 or feature_matrix.shape[1] != 18:
        raise ValueError("expected the verified 18-feature training-role condition matrix")
    side = feature_matrix[:, SIDE_FEATURE_START : SIDE_FEATURE_START + len(SIDE_INPUT_KEYS)]
    if side.shape[1] != 8 or not np.isfinite(side).all():
        raise ValueError("side-state inputs must contain eight finite features")

    metadata = _read_json(INPUT_AUDIT / "training_role_case_metadata.json")["rows"]
    case_metadata = {str(row["case_sha256"]): row for row in metadata}
    audit_summary = _read_json(INPUT_AUDIT / "summary.json")
    audit_rows = {
        str(row["case_sha256"]): row
        for row in audit_summary["parameter_2_static_input_and_oof_metrics"]
    }
    if len(case_metadata) != 37 or len(audit_rows) != 6:
        raise ValueError("static input audit does not cover the frozen training role")

    cases: list[dict[str, Any]] = []
    for fold in folds:
        validation_rows = fold["validation_rows"]
        for case in fold["validation_cases"]:
            if int(case["parameter_group"]) != 2:
                continue
            case_sha256 = str(case["case_sha256"])
            meta = case_metadata[case_sha256]
            if int(meta["held_out_fold"]) != int(fold["fold"]):
                raise ValueError("the side-state case-to-fold map differs from the frozen input audit")
            case_rows = validation_rows[
                np.asarray(data["case_hashes"], dtype="U64")[validation_rows] == case_sha256
            ]
            if len(case_rows) != 2 or set(map(int, data["stages"][case_rows])) != {2, 4}:
                raise ValueError("each Parameter 2 condition must contribute one Stage 2 and one Stage 4 record")
            row_by_stage = {int(data["stages"][row]): int(row) for row in case_rows}

            controls: dict[str, Any] = {}
            for feature_index, feature_name in enumerate(SIDE_INPUT_KEYS):
                column = SIDE_FEATURE_START + feature_index
                training_values = feature_matrix[fold["training_rows"], column]
                mean = float(np.mean(training_values))
                population_sd = float(np.std(training_values, ddof=0))
                minimum = float(np.min(training_values))
                maximum = float(np.max(training_values))
                stage_values: dict[str, Any] = {}
                for stage in (2, 4):
                    value = float(feature_matrix[row_by_stage[stage], column])
                    stage_values[str(stage)] = {
                        "value": value,
                        "fold_training_min": minimum,
                        "fold_training_max": maximum,
                        "fold_training_mean": mean,
                        "fold_training_population_sd": population_sd,
                        "model_standardized_value": (value - mean) / population_sd if population_sd else 0.0,
                        "outside_fold_training_range": bool(value < minimum or value > maximum),
                    }
                controls[feature_name] = stage_values

            cases.append(
                {
                    "case_sha256": case_sha256,
                    "held_out_fold": int(fold["fold"]),
                    "pressure_Pa": float(meta["controls"]["pressure_Pa"]),
                    "pressure_outside_fold_training_range": bool(
                        audit_rows[case_sha256]["controls"]["pressure_Pa"]["outside_fold_training_range"]
                    ),
                    "fno2d_seed_mean_oof_full_field_rmse_K": audit_rows[case_sha256]["oof_full_field_rmse_K"]["FNO2D"]["mean"],
                    "side_states": controls,
                }
            )
    cases.sort(key=lambda row: row["case_sha256"])
    if len(cases) != 6:
        raise ValueError("the side-state range audit did not cover the six Parameter 2 conditions")

    feature_summary = {}
    for feature_name in SIDE_INPUT_KEYS:
        stage_summary = {}
        for stage in (2, 4):
            records = [row["side_states"][feature_name][str(stage)] for row in cases]
            z_values = [float(row["model_standardized_value"]) for row in records]
            stage_summary[str(stage)] = {
                "parameter_2_case_count": len(records),
                "out_of_training_range_case_count": sum(
                    bool(row["outside_fold_training_range"]) for row in records
                ),
                "maximum_absolute_model_standardized_value": float(max(abs(value) for value in z_values)),
                "maximum_absolute_z_case_sha256": cases[int(np.argmax(np.abs(z_values)))]["case_sha256"],
            }
        feature_summary[feature_name] = stage_summary

    worst_pressure_cases = [row for row in cases if row["pressure_outside_fold_training_range"]]
    if len(worst_pressure_cases) != 1:
        raise ValueError("expected exactly one Parameter 2 pressure extrapolation case from the source audit")
    worst_pressure_case = worst_pressure_cases[0]
    return {
        "schema": "fno2d_parameter2_side_state_range_audit_v1",
        "status": "completed_training_role_parameter2_side_state_range_audit",
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "training_role_case_count": data["training_case_count"],
        "training_role_parameter_group_counts": {"Parameter 1": 31, "Parameter 2": 6},
        "parameter_2_case_count": len(cases),
        "side_state_feature_order": list(SIDE_INPUT_KEYS),
        "fold_feature_standardization": "mean and population standard deviation across both stages in fold training rows only",
        "feature_summary_by_stage": feature_summary,
        "parameter_2_case_side_state_and_pressure_ranges": cases,
        "high_pressure_case_sha256": worst_pressure_case["case_sha256"],
        "high_pressure_case_side_state_out_of_range_features_by_stage": {
            str(stage): [
                feature_name
                for feature_name in SIDE_INPUT_KEYS
                if worst_pressure_case["side_states"][feature_name][str(stage)]["outside_fold_training_range"]
            ]
            for stage in (2, 4)
        },
        "access_contract": {
            "metadata_role": "the frozen 37-condition training role only",
            "calibration_or_test_fields_read": False,
            "fresh_training_calls": 0,
            "fresh_solver_calls": 0,
        },
        "interpretation_boundary": (
            "The side-state range audit describes fold-local feature extrapolation in six post-hoc selected "
            "Parameter 2 OOF conditions. It does not establish causality or generalization."
        ),
    }


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("audit output must remain inside the repository workspace") from error
    if output.exists():
        raise FileExistsError(f"preserve prior evidence; choose a new output directory: {output}")
    data = _load_training_only()
    folds = _folds(data)
    input_protocol = _read_json(INPUT_AUDIT / "protocol.json")
    input_verification = _read_json(INPUT_AUDIT / "verification.json")
    if input_verification.get("status") != "verified_training_role_static_input_range_audit":
        raise ValueError("the source static input audit is not verified")
    if input_verification.get("summary_sha256") != _hash_json(INPUT_AUDIT / "summary.json"):
        raise ValueError("the source static input summary hash differs from its verification")
    if input_protocol.get("source", {}).get("dataset_source_content_sha256") != data[
        "dataset_source_content_sha256"
    ]:
        raise ValueError("the static-input and side-state audits use different dataset content")
    if data["calibration_test_fields_read"] or data["solver_calls"] != 0:
        raise ValueError("training-only data loading violated the sealed-role or no-solver contract")
    summary = _calculate(data, folds)
    output.mkdir(parents=True)
    _write_json(output / "summary.json", summary)
    protocol = {
        "schema": "fno2d_parameter2_side_state_range_protocol_v1",
        "status": "prepared_training_role_parameter2_side_state_range_audit",
        "purpose": "Check fold-local extrapolation in the eight side-state features after a static pressure-range clue.",
        "data_contract": {
            "dataset_source_content_sha256": data["dataset_source_content_sha256"],
            "dataset_file_sha256": data["dataset_file_sha256"],
            "split_protocol_sha256": data["split_protocol_sha256"],
            "training_role_case_count": data["training_case_count"],
            "training_field_record_count": data["training_field_count"],
            "calibration_or_test_fields_read": False,
            "fresh_solver_calls": 0,
        },
        "source_audits": {
            "static_input_protocol_sha256": _hash_json(INPUT_AUDIT / "protocol.json"),
            "static_input_verification_sha256": _hash_json(INPUT_AUDIT / "verification.json"),
            "static_input_summary_sha256": _hash_json(INPUT_AUDIT / "summary.json"),
            "fno2d_protocol_sha256": _hash_json(FNO_STUDY / "protocol.json"),
        },
        "feature_contract": {
            "side_state_feature_order": list(SIDE_INPUT_KEYS),
            "condition_feature_start_index_zero_based": SIDE_FEATURE_START,
            "standardization": "recompute fold-wise from training field-record rows only, matching the FNO2D scaler",
        },
        "fold_assignment": fno._fold_view(folds),
        "source_sha256": {
            "runner": _sha256(Path(__file__).resolve()),
            "cohort_operator_runner": _sha256(ROOT / "examples/operator_training_cohort_case_cv.py"),
            "fno2d_runner": _sha256(ROOT / "examples/fno2d_training_role_case_cv.py"),
            "side_state_model_contract": _sha256(ROOT / "SciML/models/v11/spatiotemporal_operator.py"),
        },
        "output_path": output.relative_to(ROOT).as_posix(),
    }
    _write_json(output / "protocol.json", protocol)
    verification = {
        "status": "verified_training_role_parameter2_side_state_range_audit",
        "protocol_sha256": _hash_json(output / "protocol.json"),
        "summary_sha256": _hash_json(output / "summary.json"),
        "training_role_case_count": 37,
        "parameter_2_cases_audited": 6,
        "side_state_features_audited": len(SIDE_INPUT_KEYS),
        "calibration_or_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    _write_json(output / "verification.json", verification)
    return verify(output)


def verify(output: Path) -> dict[str, Any]:
    output = output.resolve()
    protocol = _read_json(output / "protocol.json")
    saved_summary = _read_json(output / "summary.json")
    saved_verification = _read_json(output / "verification.json")
    data = _load_training_only()
    folds = _folds(data)
    if data["calibration_test_fields_read"] or data["solver_calls"] != 0:
        raise ValueError("training-only verification violated the sealed-role or no-solver contract")
    if protocol.get("data_contract", {}).get("dataset_file_sha256") != data["dataset_file_sha256"]:
        raise ValueError("training-role dataset file hashes changed after the side-state audit")
    if protocol.get("fold_assignment") != fno._fold_view(folds):
        raise ValueError("side-state audit folds differ from the verified FNO2D folds")
    input_protocol_path = INPUT_AUDIT / "protocol.json"
    source_audit_hashes = {
        "static_input_protocol_sha256": _hash_json(input_protocol_path),
        "static_input_verification_sha256": _hash_json(INPUT_AUDIT / "verification.json"),
        "static_input_summary_sha256": _hash_json(INPUT_AUDIT / "summary.json"),
        "fno2d_protocol_sha256": _hash_json(FNO_STUDY / "protocol.json"),
    }
    if protocol.get("source_audits") != source_audit_hashes:
        raise ValueError("one or more linked audit evidence hashes changed")
    if protocol.get("source_sha256") != {
        "runner": _sha256(Path(__file__).resolve()),
        "cohort_operator_runner": _sha256(ROOT / "examples/operator_training_cohort_case_cv.py"),
        "fno2d_runner": _sha256(ROOT / "examples/fno2d_training_role_case_cv.py"),
        "side_state_model_contract": _sha256(ROOT / "SciML/models/v11/spatiotemporal_operator.py"),
    }:
        raise ValueError("one or more side-state audit source hashes changed")
    recomputed = _calculate(data, folds)
    if recomputed != saved_summary:
        raise ValueError("saved side-state range summary differs from recomputation")
    if _hash_json(output / "protocol.json") != saved_verification.get("protocol_sha256"):
        raise ValueError("side-state audit protocol hash differs from verification")
    if _hash_json(output / "summary.json") != saved_verification.get("summary_sha256"):
        raise ValueError("side-state audit summary hash differs from verification")
    return {
        "status": saved_verification["status"],
        "summary_recomputed": True,
        "training_role_case_count": 37,
        "parameter_2_cases_audited": 6,
        "side_state_features_audited": len(SIDE_INPUT_KEYS),
        "high_pressure_case_sha256": saved_summary["high_pressure_case_sha256"],
        "high_pressure_case_side_state_out_of_range_features_by_stage": saved_summary[
            "high_pressure_case_side_state_out_of_range_features_by_stage"
        ],
        "calibration_or_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

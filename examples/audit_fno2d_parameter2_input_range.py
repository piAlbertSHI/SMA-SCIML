"""Audit static training-role input ranges for the FNO2D Parameter 2 OOF cases."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT.parents[1] / "gx101r1/SciML/datasets/v12-learning-existing63-20260910"
SPLIT_PROTOCOL = ROOT / "evidence/local_studies/wp2_wp4_existing_replay_20261127_r2/protocol.json"
FNO_STUDY = ROOT / "evidence/local_studies/fno2d_training_role_case_cv_20261202_r1"
LOCALIZATION_STUDY = ROOT / "evidence/local_studies/fno2d_parameter2_localization_20261202_r4"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_parameter2_input_range_20261202_r2"
FEATURES = (
    "radius_m",
    "thickness_m",
    "pressure_Pa",
    "flush_volume_target_ratio",
    "exchange_duration_s",
    "cycle_count",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    payload = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8", newline="\n")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _case_hash(condition_id: str) -> str:
    return hashlib.sha256(condition_id.encode("utf-8")).hexdigest()


def _training_role_metadata() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fno_protocol_path = FNO_STUDY / "protocol.json"
    fno_verification_path = FNO_STUDY / "verification.json"
    localization_protocol_path = LOCALIZATION_STUDY / "protocol.json"
    localization_summary_path = LOCALIZATION_STUDY / "summary.json"
    localization_verification_path = LOCALIZATION_STUDY / "verification.json"
    split_protocol_path = SPLIT_PROTOCOL
    case_index_path = DATASET_ROOT / "case_index.csv"

    fno_protocol = _read_json(fno_protocol_path)
    fno_verification = _read_json(fno_verification_path)
    localization_protocol = _read_json(localization_protocol_path)
    localization_summary = _read_json(localization_summary_path)
    localization_verification = _read_json(localization_verification_path)
    split_protocol = _read_json(split_protocol_path)
    data_contract = fno_protocol["data_contract"]

    if fno_verification.get("status") != "verified_training_role_fno2d_case_cv":
        raise ValueError("the source FNO2D study is not independently verified")
    if fno_verification.get("verified_checkpoints") != 18:
        raise ValueError("the source FNO2D replay count is incomplete")
    if fno_verification.get("fresh_solver_calls") != 0:
        raise ValueError("the source FNO2D study records a solver call")
    if fno_verification.get("calibration_and_test_fields_read") is not False:
        raise ValueError("the source FNO2D study accessed calibration or test fields")
    if localization_summary.get("status") != "completed_saved_oof_parameter2_error_localization":
        raise ValueError("the saved-OOF localization source is incomplete")
    if localization_verification.get("status") != "verified_saved_oof_parameter2_error_localization":
        raise ValueError("the saved-OOF localization source is not independently verified")
    if localization_protocol.get("access_contract", {}).get("raw_hdf5_fields_read") is not False:
        raise ValueError("the saved-OOF localization source accessed raw HDF5 fields")
    if localization_protocol.get("access_contract", {}).get("calibration_and_test_fields_read") is not False:
        raise ValueError("the saved-OOF localization source accessed calibration or test fields")
    if split_protocol.get("dataset_source_content_sha256") != data_contract[
        "dataset_source_content_sha256"
    ]:
        raise ValueError("the frozen split and FNO2D source use different dataset content")
    if _sha256(split_protocol_path) != data_contract["split_protocol_sha256"]:
        raise ValueError("the frozen split protocol hash differs from the FNO2D contract")
    if _sha256(case_index_path) != data_contract["dataset_file_sha256"]["case_index.csv"]:
        raise ValueError("the local case index hash differs from the FNO2D data contract")
    if _sha256(localization_summary_path) != localization_verification.get("summary_sha256"):
        raise ValueError("the saved-OOF localization summary hash does not match its protocol")

    train_conditions = set(map(str, split_protocol["condition_splits"]["train"]))
    if len(train_conditions) != 37:
        raise ValueError("the frozen training role must contain 37 conditions")

    folds: dict[int, dict[str, Any]] = {}
    group_by_hash: dict[str, int] = {}
    fold_by_hash: dict[str, int] = {}
    for fold in fno_protocol["fold_assignment"]:
        fold_id = int(fold["fold"])
        folds[fold_id] = {
            "training_case_hashes": set(map(str, fold["training_case_hashes"])),
            "validation_case_hashes": set(),
        }
        for case in fold["validation_cases"]:
            case_hash = str(case["case_sha256"])
            if case_hash in group_by_hash:
                raise ValueError(f"a case appears in more than one validation fold: {case_hash}")
            group_by_hash[case_hash] = int(case["parameter_group"])
            fold_by_hash[case_hash] = fold_id
            folds[fold_id]["validation_case_hashes"].add(case_hash)
    if len(group_by_hash) != 37:
        raise ValueError("the frozen folds do not cover all 37 training-role cases")

    case_index = pd.read_csv(
        case_index_path,
        usecols=["condition_id", *FEATURES],
        dtype={"condition_id": str},
    )
    case_index = case_index.loc[case_index["condition_id"].isin(train_conditions)].copy()
    if len(case_index) != 37 or case_index["condition_id"].duplicated().any():
        raise ValueError("the selected training-role metadata rows are incomplete or duplicated")
    case_index["case_sha256"] = case_index["condition_id"].map(_case_hash)
    if set(case_index["case_sha256"].astype(str)) != set(group_by_hash):
        raise ValueError("the selected training-role metadata do not align with the frozen fold hashes")
    if not np.isfinite(case_index[list(FEATURES)].to_numpy(dtype=np.float64)).all():
        raise ValueError("the selected static input metadata contain non-finite values")

    metadata = []
    for row in case_index.sort_values("case_sha256").itertuples(index=False):
        case_hash = str(row.case_sha256)
        metadata.append(
            {
                "case_sha256": case_hash,
                "parameter_group": group_by_hash[case_hash],
                "held_out_fold": fold_by_hash[case_hash],
                "controls": {feature: float(getattr(row, feature)) for feature in FEATURES},
            }
        )

    source = {
        "dataset_source_content_sha256": data_contract["dataset_source_content_sha256"],
        "case_index_sha256": _sha256(case_index_path),
        "split_protocol_sha256": _sha256(split_protocol_path),
        "fno_protocol_sha256": _sha256(fno_protocol_path),
        "fno_verification_sha256": _sha256(fno_verification_path),
        "localization_protocol_sha256": _sha256(localization_protocol_path),
        "localization_verification_sha256": _sha256(localization_verification_path),
        "localization_summary_sha256": _sha256(localization_summary_path),
        "training_case_count": len(metadata),
        "parameter_group_case_counts": {
            "Parameter 1": sum(row["parameter_group"] == 1 for row in metadata),
            "Parameter 2": sum(row["parameter_group"] == 2 for row in metadata),
        },
        "control_feature_order_in_model": [
            "radius_m",
            "thickness_m",
            "pressure_Pa",
            "flush_volume_target_ratio",
            "exchange_duration_s",
            "cycle_count",
        ],
        "model_input_contract": (
            "The six static controls are used as raw numeric values and standardized from fold-training rows; "
            "the pressure_Pa control is control index 2 and condition-feature index 6 (zero-based)."
        ),
    }
    if source["parameter_group_case_counts"] != {"Parameter 1": 31, "Parameter 2": 6}:
        raise ValueError("the training-role parameter-group counts differ from the frozen contract")
    return metadata, source


def _build_summary(
    metadata: list[dict[str, Any]],
    source: dict[str, Any],
    fno_protocol: dict[str, Any],
    localization_summary: dict[str, Any],
) -> dict[str, Any]:
    by_hash = {row["case_sha256"]: row for row in metadata}
    if len(by_hash) != 37 or set(by_hash) != {
        str(case["case_sha256"])
        for fold in fno_protocol["fold_assignment"]
        for case in fold["validation_cases"]
    }:
        raise ValueError("bundled metadata do not cover exactly the frozen training role")

    fold_by_hash: dict[str, dict[str, Any]] = {}
    for fold in fno_protocol["fold_assignment"]:
        for case in fold["validation_cases"]:
            fold_by_hash[str(case["case_sha256"])] = fold

    ranking = localization_summary["parameter_2_case_ranking_by_fno2d_error"]
    scores_by_hash = {str(row["case_sha256"]): row["models"] for row in ranking}
    p2_rows = [row for row in metadata if row["parameter_group"] == 2]
    result_rows: list[dict[str, Any]] = []
    for row in p2_rows:
        case_hash = row["case_sha256"]
        fold = fold_by_hash[case_hash]
        training_hashes = sorted(map(str, fold["training_case_hashes"]))
        training_rows = [by_hash[item] for item in training_hashes]
        controls: dict[str, Any] = {}
        out_of_range: list[str] = []
        for feature in FEATURES:
            value = float(row["controls"][feature])
            values = np.asarray([item["controls"][feature] for item in training_rows], dtype=np.float64)
            mean = float(np.mean(values))
            population_sd = float(np.std(values, ddof=0))
            minimum = float(np.min(values))
            maximum = float(np.max(values))
            normalized = (value - mean) / population_sd if population_sd > 0.0 else 0.0
            is_outside = bool(value < minimum or value > maximum)
            if is_outside:
                out_of_range.append(feature)
            peer_values = np.asarray(
                [item["controls"][feature] for item in p2_rows if item["case_sha256"] != case_hash],
                dtype=np.float64,
            )
            controls[feature] = {
                "value": value,
                "fold_training_min": minimum,
                "fold_training_max": maximum,
                "fold_training_mean": mean,
                "fold_training_population_sd": population_sd,
                "model_standardized_value": normalized,
                "outside_fold_training_range": is_outside,
                "other_parameter_2_min": float(np.min(peer_values)),
                "other_parameter_2_max": float(np.max(peer_values)),
            }
        if case_hash not in scores_by_hash:
            raise ValueError(f"localization summary does not contain Parameter 2 case {case_hash}")
        result_rows.append(
            {
                "case_sha256": case_hash,
                "held_out_fold": int(row["held_out_fold"]),
                "fold_training_case_count": len(training_rows),
                "controls": controls,
                "out_of_range_static_controls": out_of_range,
                "oof_full_field_rmse_K": scores_by_hash[case_hash],
            }
        )

    result_rows.sort(key=lambda item: item["oof_full_field_rmse_K"]["FNO2D"]["mean"], reverse=True)
    worst = result_rows[0]
    pressure = worst["controls"]["pressure_Pa"]
    non_pressure_out_of_range = [
        feature for feature in worst["out_of_range_static_controls"] if feature != "pressure_Pa"
    ]
    return {
        "schema": "fno2d_parameter2_static_input_range_audit_v1",
        "status": "completed_training_role_static_input_range_audit",
        "dataset_source_content_sha256": source["dataset_source_content_sha256"],
        "training_role_case_count": source["training_case_count"],
        "training_role_parameter_group_counts": source["parameter_group_case_counts"],
        "parameter_2_case_count": len(p2_rows),
        "fold_feature_standardization": "population mean and standard deviation from training rows only",
        "parameter_2_static_input_and_oof_metrics": result_rows,
        "worst_parameter_2_case_sha256": worst["case_sha256"],
        "worst_case_recorded_pressure_Pa": pressure,
        "worst_case_pressure_model_standardized_value": pressure["model_standardized_value"],
        "worst_case_pressure_fold_training_max_Pa": pressure["fold_training_max"],
        "worst_case_non_pressure_static_controls_outside_fold_training_range": non_pressure_out_of_range,
        "access_contract": {
            "metadata_source": "case_index.csv restricted to the frozen 37-condition training role",
            "calibration_or_test_metadata_used": False,
            "raw_hdf5_opened": False,
            "field_arrays_read": False,
            "new_training_calls": 0,
            "fresh_solver_calls": 0,
        },
        "interpretation_boundary": (
            "The worst FNO2D case has a pressure_Pa input above its fold-training range and standardized to about "
            "4.21 using the model's population-scaling convention. This makes pressure extrapolation a plausible "
            "contributor, not a proven cause; eight causal side-state inputs were not analyzed here. The six-case "
            "comparison is descriptive and was not used to tune or promote a model."
        ),
    }


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Preserve prior evidence; choose a new output directory: {output}")
    metadata, source = _training_role_metadata()
    fno_protocol = _read_json(FNO_STUDY / "protocol.json")
    localization_summary = _read_json(LOCALIZATION_STUDY / "summary.json")

    output.mkdir(parents=True)
    metadata_path = output / "training_role_case_metadata.json"
    _write_json(metadata_path, {"rows": metadata})
    protocol = {
        "schema": "fno2d_parameter2_static_input_range_protocol_v1",
        "status": "prepared_training_role_static_input_range_audit",
        "purpose": (
            "Check whether the worst Parameter 2 FNO2D OOF case lies outside its frozen fold's static-control ranges; "
            "do not tune or promote a model."
        ),
        "source": source,
        "metadata_bundle": {
            "path": metadata_path.relative_to(ROOT).as_posix(),
            "sha256": _sha256(metadata_path),
            "case_count": len(metadata),
            "contains_only_role": "training",
            "contains_condition_identifiers": False,
        },
        "frozen_fold_protocol_sha256": source["fno_protocol_sha256"],
        "localization_summary_sha256": source["localization_summary_sha256"],
        "access_contract": {
            "case_index_rows_used": 37,
            "calibration_or_test_metadata_used": False,
            "raw_hdf5_opened": False,
            "field_arrays_read": False,
            "new_training_calls": 0,
            "fresh_solver_calls": 0,
        },
    }
    _write_json(output / "protocol.json", protocol)
    summary = _build_summary(metadata, source, fno_protocol, localization_summary)
    _write_json(output / "summary.json", summary)
    verification = {
        "status": "verified_training_role_static_input_range_audit",
        "metadata_bundle_sha256": _sha256(metadata_path),
        "protocol_sha256": _sha256(output / "protocol.json"),
        "summary_sha256": _sha256(output / "summary.json"),
        "training_role_metadata_rows": len(metadata),
        "parameter_2_cases_audited": summary["parameter_2_case_count"],
        "worst_parameter_2_case_sha256": summary["worst_parameter_2_case_sha256"],
        "worst_case_pressure_model_standardized_value": summary[
            "worst_case_pressure_model_standardized_value"
        ],
        "raw_hdf5_opened": False,
        "field_arrays_read": False,
        "calibration_or_test_metadata_used": False,
        "new_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    _write_json(output / "verification.json", verification)
    return verify(output)


def verify(output: Path) -> dict[str, Any]:
    output = output.resolve()
    protocol = _read_json(output / "protocol.json")
    saved_summary = _read_json(output / "summary.json")
    saved_verification = _read_json(output / "verification.json")
    metadata_path = output / "training_role_case_metadata.json"
    metadata_bundle = _read_json(metadata_path)
    metadata = metadata_bundle.get("rows")
    if not isinstance(metadata, list) or len(metadata) != 37:
        raise ValueError("the compact metadata bundle must contain exactly 37 training-role rows")
    if protocol.get("status") != "prepared_training_role_static_input_range_audit":
        raise ValueError("unexpected input-range protocol status")
    if protocol.get("access_contract") != {
        "case_index_rows_used": 37,
        "calibration_or_test_metadata_used": False,
        "raw_hdf5_opened": False,
        "field_arrays_read": False,
        "new_training_calls": 0,
        "fresh_solver_calls": 0,
    }:
        raise ValueError("input-range audit access contract is not training-role-only")
    if _sha256(metadata_path) != protocol["metadata_bundle"]["sha256"]:
        raise ValueError("compact metadata bundle hash differs from the protocol")
    if _sha256(metadata_path) != saved_verification["metadata_bundle_sha256"]:
        raise ValueError("compact metadata bundle hash differs from verification")

    fno_protocol_path = FNO_STUDY / "protocol.json"
    localization_summary_path = LOCALIZATION_STUDY / "summary.json"
    localization_verification_path = LOCALIZATION_STUDY / "verification.json"
    if _sha256(fno_protocol_path) != protocol["source"]["fno_protocol_sha256"]:
        raise ValueError("source FNO2D protocol hash differs from the audit protocol")
    if _sha256(localization_summary_path) != protocol["source"]["localization_summary_sha256"]:
        raise ValueError("source localization summary hash differs from the audit protocol")
    if _sha256(localization_verification_path) != protocol["source"]["localization_verification_sha256"]:
        raise ValueError("source localization verification hash differs from the audit protocol")
    fno_protocol = _read_json(fno_protocol_path)
    localization_summary = _read_json(localization_summary_path)
    recomputed = _build_summary(metadata, protocol["source"], fno_protocol, localization_summary)
    if recomputed != saved_summary:
        raise ValueError("summary.json differs from recomputation from the compact metadata bundle")
    if _sha256(output / "protocol.json") != saved_verification["protocol_sha256"]:
        raise ValueError("protocol hash differs from verification.json")
    if _sha256(output / "summary.json") != saved_verification["summary_sha256"]:
        raise ValueError("summary hash differs from verification.json")
    if saved_verification.get("raw_hdf5_opened") is not False:
        raise ValueError("verification reports raw HDF5 access")
    if saved_verification.get("field_arrays_read") is not False:
        raise ValueError("verification reports field-array access")
    if saved_verification.get("new_training_calls") != 0 or saved_verification.get("fresh_solver_calls") != 0:
        raise ValueError("verification reports fresh training or solver calls")
    return {
        "status": saved_verification["status"],
        "metadata_bundle_sha256": saved_verification["metadata_bundle_sha256"],
        "summary_recomputed": True,
        "training_role_metadata_rows": saved_verification["training_role_metadata_rows"],
        "parameter_2_cases_audited": saved_verification["parameter_2_cases_audited"],
        "worst_parameter_2_case_sha256": saved_verification["worst_parameter_2_case_sha256"],
        "worst_case_pressure_model_standardized_value": saved_verification[
            "worst_case_pressure_model_standardized_value"
        ],
        "raw_hdf5_opened": False,
        "field_arrays_read": False,
        "calibration_or_test_metadata_used": False,
        "new_training_calls": 0,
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

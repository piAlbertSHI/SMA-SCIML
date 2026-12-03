"""Audit the common interface of the saved WP4 operator candidates.

This is a metadata and saved-prediction audit. It checks architecture
descriptions, tensor shapes, stage/channel/parameter-group coverage and exact
entry preservation. It does not train, fit weights, open the dataset archive,
or call a physical solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from examples.audit_operator_equal_weight_ensemble import (
    DEFAULT_OUTPUT as ENSEMBLE_OUTPUT,
    FAMILIES,
    _gather_predictions,
    _json_bytes,
    _sha256_file,
    _verify,
)


ROOT = Path(__file__).resolve().parents[1]
OPERATOR_RUN = ROOT / "evidence/local_studies/operator_training_cohort_case_cv_20261202_r1"
FNO_RUN = ROOT / "evidence/local_studies/fno2d_training_role_case_cv_20261202_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_architecture_contract_20261203_r1"
FIELD_SHAPE = (2, 50, 101)
SEEDS = ("20261121", "20261122", "20261123")
FOLDS = tuple(range(1, 7))


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_manifest() -> dict[str, str]:
    paths = [
        OPERATOR_RUN / "protocol.json",
        OPERATOR_RUN / "summary.json",
        OPERATOR_RUN / "verification.json",
        FNO_RUN / "protocol.json",
        FNO_RUN / "summary.json",
        FNO_RUN / "verification.json",
        ENSEMBLE_OUTPUT / "protocol.json",
        ENSEMBLE_OUTPUT / "summary.json",
        ENSEMBLE_OUTPUT / "verification.json",
    ]
    result: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"architecture audit input is missing: {_relative(path)}")
        result[_relative(path)] = _sha256_file(path)
    return dict(sorted(result.items()))


def _protocol() -> dict[str, Any]:
    ensemble_verification = _verify(ENSEMBLE_OUTPUT)
    operator_protocol = _read_json(OPERATOR_RUN / "protocol.json")
    fno_protocol = _read_json(FNO_RUN / "protocol.json")
    return {
        "status": "prepared_operator_architecture_contract_audit",
        "date": "2026-12-03",
        "purpose": "Check shared tensor and interface contracts for the saved WP4 operator candidates and their fixed four-family mean.",
        "upstream_ensemble": {
            "directory": _relative(ENSEMBLE_OUTPUT),
            "verification_status": ensemble_verification["status"],
            "verification_sha256": _sha256_file(ENSEMBLE_OUTPUT / "verification.json"),
        },
        "source_runs": {
            "operator_cv": {
                "directory": _relative(OPERATOR_RUN),
                "protocol_sha256": _sha256_file(OPERATOR_RUN / "protocol.json"),
                "summary_sha256": _sha256_file(OPERATOR_RUN / "summary.json"),
                "verification_sha256": _sha256_file(OPERATOR_RUN / "verification.json"),
            },
            "fno2d_cv": {
                "directory": _relative(FNO_RUN),
                "protocol_sha256": _sha256_file(FNO_RUN / "protocol.json"),
                "summary_sha256": _sha256_file(FNO_RUN / "summary.json"),
                "verification_sha256": _sha256_file(FNO_RUN / "verification.json"),
            },
        },
        "declared_contracts": {
            "operator_models": operator_protocol["models"],
            "fno2d_model": fno_protocol["model"],
            "fno2d_input_and_objective": fno_protocol["input_and_objective_contract"],
            "field_shape_per_record": operator_protocol["data_contract"]["field_shape_per_record"],
            "parameter_group_public_labels": fno_protocol["input_and_objective_contract"]["parameter_group_public_labels"],
        },
        "frozen_checks": {
            "folds": list(FOLDS),
            "seeds": list(SEEDS),
            "field_shape": list(FIELD_SHAPE),
            "required_channels": ["SMA", "HTF"],
            "required_stages": [2, 4],
            "required_parameter_groups": ["Parameter 1", "Parameter 2"],
            "calibration_and_test_fields_read": False,
            "fresh_training_calls_allowed": 0,
            "physical_solver_calls_allowed": 0,
        },
        "source_file_sha256": _source_manifest(),
        "audit_script_sha256": _sha256_file(Path(__file__)),
    }


def _audit(data: dict[str, Any]) -> dict[str, Any]:
    truth = data["truth"]
    groups = data["groups"]
    stages = data["stages"]
    hashes = data["case_hashes"]
    family_predictions = data["family_predictions"]
    candidate_predictions = data["candidate_predictions"]
    predictions = {**family_predictions, **candidate_predictions}
    checks: dict[str, Any] = {}

    checks["truth_shape"] = list(truth.shape)
    checks["all_prediction_shapes_match"] = all(value.shape == truth.shape for value in predictions.values())
    checks["all_predictions_finite"] = bool(all(np.isfinite(value).all() for value in predictions.values()))
    checks["truth_finite"] = bool(np.isfinite(truth).all())
    checks["channel_count"] = int(truth.shape[1])
    checks["time_node_count"] = int(truth.shape[2])
    checks["radial_node_count"] = int(truth.shape[3])
    checks["channel_contract"] = truth.shape[1] == FIELD_SHAPE[0]
    checks["time_space_contract"] = tuple(truth.shape[2:]) == FIELD_SHAPE[1:]
    checks["stage_values"] = sorted(int(value) for value in np.unique(stages))
    checks["stage_contract"] = checks["stage_values"] == [2, 4]
    checks["stage_record_counts"] = {
        f"stage_{stage}": int(np.count_nonzero(stages == stage)) for stage in (2, 4)
    }
    checks["unique_case_count"] = int(len(set(hashes.tolist())))
    checks["case_record_counts"] = {
        "min": int(min(np.count_nonzero(hashes == case) for case in set(hashes.tolist()))),
        "max": int(max(np.count_nonzero(hashes == case) for case in set(hashes.tolist()))),
    }
    checks["case_has_two_stages"] = checks["case_record_counts"] == {"min": 2, "max": 2}
    checks["parameter_group_values"] = sorted(int(value) for value in np.unique(groups))
    checks["parameter_group_contract"] = checks["parameter_group_values"] == [1, 2]
    checks["parameter_group_record_counts"] = {
        "Parameter 1": int(np.count_nonzero(groups == 1)),
        "Parameter 2": int(np.count_nonzero(groups == 2)),
    }
    checks["exact_entry_error_K"] = {
        name: float(np.max(np.abs(value[:, :, 0, :] - truth[:, :, 0, :])))
        for name, value in predictions.items()
    }
    checks["all_entry_gates_exact"] = all(value == 0.0 for value in checks["exact_entry_error_K"].values())
    checks["source_family_names"] = sorted(FAMILIES)
    checks["candidate_names"] = sorted(candidate_predictions)
    checks["candidate_contract"] = checks["candidate_names"] == [
        "four_family_equal_mean",
        "three_family_equal_mean",
    ]
    checks["tensor_interface_contract"] = all(
        checks[key]
        for key in (
            "all_prediction_shapes_match",
            "all_predictions_finite",
            "truth_finite",
            "channel_contract",
            "time_space_contract",
            "stage_contract",
            "case_has_two_stages",
            "parameter_group_contract",
            "all_entry_gates_exact",
            "candidate_contract",
        )
    )
    return {
        "status": "computed_operator_architecture_contract_audit",
        "checks": checks,
        "source_contract_summary": {
            "operator_input_features": 220,
            "fno2d_condition_features": 18,
            "entry_field_nodes": 101,
            "output_channels": 2,
            "output_grid": [50, 101],
            "entry_gate": "exact observed stage-entry field preservation at local time zero",
            "public_parameter_group_labels": ["Parameter 1", "Parameter 2"],
            "selection_and_promotion": "No selection, routing or promotion is performed by this audit.",
        },
        "scope": {
            "training_role_cases": 37,
            "held_out_field_records": 74,
            "calibration_and_test_fields_read": False,
            "fresh_training_calls": 0,
            "fresh_solver_calls": 0,
        },
    }


def _verification(protocol: dict[str, Any], summary_bytes: bytes, summary: dict[str, Any]) -> dict[str, Any]:
    checks = summary["checks"]
    return {
        "status": "verified_operator_architecture_contract_audit",
        "protocol_sha256": _sha256_bytes(_json_bytes(protocol)),
        "source_manifest_sha256": _sha256_bytes(_json_bytes(protocol["source_file_sha256"])),
        "upstream_ensemble_verification_passed": True,
        "source_runs_bound": 2,
        "saved_operator_families_checked": 4,
        "saved_fixed_candidates_checked": 2,
        "truth_shape": checks["truth_shape"],
        "all_prediction_shapes_match": checks["all_prediction_shapes_match"],
        "all_values_finite": checks["all_predictions_finite"] and checks["truth_finite"],
        "stage_contract": checks["stage_contract"],
        "parameter_group_contract": checks["parameter_group_contract"],
        "case_record_contract": checks["case_has_two_stages"] and checks["unique_case_count"] == 37,
        "entry_gate_exact": checks["all_entry_gates_exact"],
        "tensor_interface_contract": checks["tensor_interface_contract"],
        "summary_sha256": _sha256_bytes(summary_bytes),
        "calibration_and_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "model_promotion": False,
    }


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def _generate(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing evidence directory: {output}")
    protocol = _protocol()
    data = _gather_predictions()
    summary = _audit(data)
    summary_bytes = _json_bytes(summary)
    output.mkdir(parents=True, exist_ok=False)
    _write_new(output / "protocol.json", _json_bytes(protocol))
    _write_new(output / "summary.json", summary_bytes)
    return {
        "status": "generated_pending_verify_only",
        "output": _relative(output),
        "tensor_interface_contract": summary["checks"]["tensor_interface_contract"],
        "entry_gate_exact": summary["checks"]["all_entry_gates_exact"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def _verify_only(output: Path) -> dict[str, Any]:
    required = (output / "protocol.json", output / "summary.json")
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(f"architecture audit artifacts are incomplete in {output}")
    saved_protocol = _read_json(output / "protocol.json")
    current_protocol = _protocol()
    if saved_protocol != current_protocol:
        raise ValueError("architecture protocol/source hashes differ from current upstream evidence")
    data = _gather_predictions()
    summary = _audit(data)
    summary_bytes = _json_bytes(summary)
    if (output / "summary.json").read_bytes() != summary_bytes:
        raise ValueError("architecture summary does not recompute exactly")
    if not summary["checks"]["tensor_interface_contract"]:
        raise ValueError("one or more architecture interface gates failed")
    record = _verification(saved_protocol, summary_bytes, summary)
    verification_path = output / "verification.json"
    if verification_path.exists():
        if _read_json(verification_path) != record:
            raise ValueError("existing architecture verification record differs")
    else:
        _write_new(verification_path, _json_bytes(record))
    return {
        "status": record["status"],
        "output": _relative(output),
        "tensor_interface_contract": record["tensor_interface_contract"],
        "entry_gate_exact": record["entry_gate_exact"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    result = _verify_only(output) if args.verify_only else _generate(output)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()

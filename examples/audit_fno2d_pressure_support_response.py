"""Audit saved FNO2D error against fold-local pressure support.

This is a read-only, training-role analysis.  It joins the verified static input
range audit with the verified three-seed pressure-coordinate screen.  It does
not open field arrays, fit a model, or call the physical solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_RANGE = ROOT / "evidence/local_studies/fno2d_parameter2_input_range_20261202_r2"
LOG_SCREEN = ROOT / "evidence/local_studies/fno2d_log_pressure_screen_20261202_r2"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_pressure_support_response_20261203_r1"
STATUS = "completed_fno2d_pressure_support_response_audit"
PRESSURE = "pressure_Pa"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _rank(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        rank = (cursor + 1 + end) / 2.0
        for index, _ in ordered[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 3:
        return None
    left_rank = np.asarray(_rank(left), dtype=np.float64)
    right_rank = np.asarray(_rank(right), dtype=np.float64)
    left_centered = left_rank - float(left_rank.mean())
    right_centered = right_rank - float(right_rank.mean())
    denominator = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    if denominator == 0.0:
        return None
    return float(np.dot(left_centered, right_centered) / denominator)


def _sources() -> dict[str, str]:
    return {
        "audit_script": _sha256(Path(__file__).resolve()),
        "input_range_summary": _sha256(INPUT_RANGE / "summary.json"),
        "input_range_verification": _sha256(INPUT_RANGE / "verification.json"),
        "log_screen_summary": _sha256(LOG_SCREEN / "summary.json"),
        "log_screen_verification": _sha256(LOG_SCREEN / "verification.json"),
    }


def _load_sources() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    input_summary = _read_json(INPUT_RANGE / "summary.json")
    input_verification = _read_json(INPUT_RANGE / "verification.json")
    log_summary = _read_json(LOG_SCREEN / "summary.json")
    log_verification = _read_json(LOG_SCREEN / "verification.json")
    if input_summary.get("status") != "completed_training_role_static_input_range_audit":
        raise ValueError("the static input range source is incomplete")
    if input_verification.get("status") != "verified_training_role_static_input_range_audit":
        raise ValueError("the static input range source is not verified")
    if log_summary.get("status") != "completed_fno2d_log_pressure_multiseed_training_role_screen":
        raise ValueError("the multiseed pressure screen source is incomplete")
    if log_verification.get("status") != "verified_fno2d_log_pressure_multiseed_training_role_screen":
        raise ValueError("the multiseed pressure screen source is not verified")
    if input_verification.get("calibration_or_test_metadata_used") is not False:
        raise ValueError("the input range source read calibration or test fields")
    if log_verification.get("calibration_and_test_fields_read") is not False:
        raise ValueError("the pressure screen source read calibration or test fields")
    if input_verification.get("fresh_solver_calls") != 0 or log_verification.get("fresh_solver_calls") != 0:
        raise ValueError("a source audit reports a physical-solver call")
    if log_verification.get("fresh_training_calls") != 0:
        raise ValueError("the pressure screen verification reports fresh training")
    if input_verification.get("new_training_calls") != 0:
        raise ValueError("the input range verification reports fresh training")
    return input_summary, input_verification, log_summary, log_verification


def _build_summary() -> dict[str, Any]:
    input_summary, input_verification, log_summary, log_verification = _load_sources()
    rows_by_hash = {
        str(row["case_sha256"]): row
        for row in input_summary["parameter_2_static_input_and_oof_metrics"]
    }
    delta_by_hash = {
        str(row["case_sha256"]): row
        for row in log_summary["parameter_2_case_paired_deltas"]
    }
    if set(rows_by_hash) != set(delta_by_hash) or len(rows_by_hash) != 6:
        raise ValueError("the two verified sources do not cover the same six Parameter 2 cases")

    seeds = [int(seed) for seed in log_summary["seeds"]]
    records: list[dict[str, Any]] = []
    for case_hash in sorted(rows_by_hash):
        row = rows_by_hash[case_hash]
        delta_row = delta_by_hash[case_hash]
        pressure = row["controls"][PRESSURE]
        value = float(pressure["value"])
        minimum = float(pressure["fold_training_min"])
        maximum = float(pressure["fold_training_max"])
        standard_deviation = float(pressure["fold_training_population_sd"])
        if standard_deviation <= 0.0:
            raise ValueError(f"non-positive pressure standard deviation for {case_hash}")
        if value < minimum:
            support_excess_z = (minimum - value) / standard_deviation
        elif value > maximum:
            support_excess_z = (value - maximum) / standard_deviation
        else:
            support_excess_z = 0.0

        raw_field = row["oof_full_field_rmse_K"]["FNO2D"]
        field_delta = delta_row["metrics"]["field_rmse_K"]
        raw_seed_values = [float(item) for item in raw_field["seed_values"]]
        delta_by_seed = {str(seed): float(field_delta["per_seed_delta_K"][str(seed)]) for seed in seeds}
        transformed_seed_values = [
            raw_value + delta_by_seed[str(seed)]
            for seed, raw_value in zip(seeds, raw_seed_values, strict=True)
        ]
        records.append(
            {
                "case_sha256": case_hash,
                "case_fingerprint": case_hash[:8],
                "held_out_fold": int(row["held_out_fold"]),
                "pressure_MPa": value / 1_000_000.0,
                "fold_training_pressure_range_MPa": [minimum / 1_000_000.0, maximum / 1_000_000.0],
                "pressure_model_standardized_value": float(pressure["model_standardized_value"]),
                "pressure_support_excess_z": support_excess_z,
                "pressure_outside_fold_training_range": bool(pressure["outside_fold_training_range"]),
                "out_of_range_static_controls": list(row["out_of_range_static_controls"]),
                "raw_fno2d_full_field_rmse_K": float(raw_field["mean"]),
                "raw_fno2d_full_field_seed_values_K": raw_seed_values,
                "log_pressure_full_field_rmse_K": float(raw_field["mean"] + field_delta["mean_paired_delta_K"]),
                "log_pressure_full_field_seed_values_K": transformed_seed_values,
                "log_pressure_full_field_paired_delta_K": float(field_delta["mean_paired_delta_K"]),
                "log_pressure_full_field_relative_change_percent": float(
                    field_delta["mean_paired_relative_change_percent"]
                ),
                "sma_paired_delta_K": float(delta_row["metrics"]["sma_rmse_K"]["mean_paired_delta_K"]),
                "htf_paired_delta_K": float(delta_row["metrics"]["htf_rmse_K"]["mean_paired_delta_K"]),
            }
        )

    support_excess = [float(row["pressure_support_excess_z"]) for row in records]
    raw_error = [float(row["raw_fno2d_full_field_rmse_K"]) for row in records]
    transformed_change = [float(row["log_pressure_full_field_paired_delta_K"]) for row in records]
    outside_cases = [row["case_fingerprint"] for row in records if row["pressure_outside_fold_training_range"]]
    largest_error = max(records, key=lambda row: row["raw_fno2d_full_field_rmse_K"])
    largest_worsening = max(records, key=lambda row: row["log_pressure_full_field_paired_delta_K"])
    return {
        "schema": "fno2d_pressure_support_response_audit_v1",
        "status": STATUS,
        "source_sha256": _sources(),
        "source_evidence": {
            "static_input_range": INPUT_RANGE.relative_to(ROOT).as_posix(),
            "multiseed_pressure_screen": LOG_SCREEN.relative_to(ROOT).as_posix(),
        },
        "training_role_case_count": int(input_summary["training_role_case_count"]),
        "parameter_2_case_count": len(records),
        "seed_count": len(seeds),
        "seeds": seeds,
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
        "parameter_2_records": records,
        "aggregate": {
            "pressure_outside_fold_training_range_case_count": len(outside_cases),
            "pressure_outside_fold_training_range_fingerprints": outside_cases,
            "spearman_pressure_support_excess_z_vs_raw_fno2d_rmse": _spearman(support_excess, raw_error),
            "spearman_pressure_support_excess_z_vs_log_pressure_paired_delta": _spearman(
                support_excess, transformed_change
            ),
            "largest_raw_fno2d_error_case_fingerprint": largest_error["case_fingerprint"],
            "largest_raw_fno2d_error_K": largest_error["raw_fno2d_full_field_rmse_K"],
            "largest_log_pressure_worsening_case_fingerprint": largest_worsening["case_fingerprint"],
            "largest_log_pressure_worsening_delta_K": largest_worsening["log_pressure_full_field_paired_delta_K"],
        },
        "interpretation_boundary": (
            "This six-case, same-cohort analysis describes pressure support and saved OOF behavior. "
            "It does not estimate a causal effect, does not validate an unseen parameter group, and was not used "
            "to tune or promote FNO2D."
        ),
        "source_verification": {
            "input_range_status": input_verification["status"],
            "pressure_screen_status": log_verification["status"],
        },
    }


def _protocol(output: Path) -> dict[str, Any]:
    return {
        "schema": "fno2d_pressure_support_response_protocol_v1",
        "status": "prepared_fno2d_pressure_support_response_audit",
        "output_path": output.relative_to(ROOT).as_posix(),
        "purpose": "Read-only join of verified FNO2D pressure support and three-seed saved OOF response.",
        "inputs": {
            "static_input_range": INPUT_RANGE.relative_to(ROOT).as_posix(),
            "multiseed_pressure_screen": LOG_SCREEN.relative_to(ROOT).as_posix(),
        },
        "data_contract": {
            "training_role_only": True,
            "calibration_and_test_fields_read": False,
            "fresh_solver_calls": 0,
            "fresh_training_calls": 0,
        },
        "source_sha256": _sources(),
    }


def verify(output: Path) -> dict[str, Any]:
    output = output.resolve()
    protocol = _read_json(output / "protocol.json")
    saved = _read_json(output / "summary.json")
    if protocol.get("status") != "prepared_fno2d_pressure_support_response_audit":
        raise ValueError("unexpected support-response protocol status")
    if protocol.get("source_sha256") != _sources():
        raise ValueError("a source evidence file changed after the support-response protocol was frozen")
    actual = _build_summary()
    if actual != saved:
        raise ValueError("support-response summary does not recompute from verified source evidence")
    if saved.get("parameter_2_case_count") != 6:
        raise ValueError("the support-response audit must cover six Parameter 2 cases")
    if saved.get("fresh_solver_calls") != 0 or saved.get("fresh_training_calls") != 0:
        raise ValueError("unexpected compute recorded by the read-only audit")
    return {
        "schema": "fno2d_pressure_support_response_verification_v1",
        "status": "verified_fno2d_pressure_support_response_audit",
        "protocol_sha256": _sha256(output / "protocol.json"),
        "summary_sha256": _sha256(output / "summary.json"),
        "parameter_2_case_count": 6,
        "source_recomputed": True,
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
    }


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    output.relative_to(ROOT.resolve())
    if output.exists():
        raise FileExistsError(f"preserve prior evidence; choose a new output directory: {output}")
    output.mkdir(parents=True)
    _write_json(output / "protocol.json", _protocol(output))
    _write_json(output / "summary.json", _build_summary())
    verification = verify(output)
    _write_json(output / "verification.json", verification)
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        result = verify(args.output.resolve())
    else:
        result = run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

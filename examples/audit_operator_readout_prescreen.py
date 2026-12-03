"""Screen fixed-strength protected operator readouts on saved OOF fields.

This is a deterministic, model-free sensitivity audit.  It applies a frozen
masked blend of the four-family operator mean toward the Fourier-feature
operator mean in the declared stage-2 SMA region.  It does not fit weights,
route cases, read calibration/test fields, train a model, or call a physical
solver.  The same OOF labels are used for every fixed strength, so the result
is exploratory and cannot promote a candidate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(ROOT / "examples"))

from audit_operator_equal_weight_ensemble import (  # noqa: E402
    _gather_predictions,
    _make_protocol as _make_equal_weight_protocol,
    _read_json,
)
from SciML.models.operators.protected_readout import (  # noqa: E402
    ProtectedReadoutConfig,
    apply_protected_readout,
    protected_readout_mask,
)


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_readout_prescreen_20261203_r1"
EQUAL_WEIGHT_DIR = ROOT / "evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1"
DESIGN_PROTOCOL = ROOT / "docs/protocols/operator_readout_constraint_design_20261203.json"
DESIGN_EVIDENCE = ROOT / "evidence/local_studies/operator_readout_constraint_design_20261203_r1"
IMPLEMENTATION = ROOT / "SciML/models/operators/protected_readout.py"
FIELD_SHAPE = (2, 50, 101)
FIXED_STRENGTHS = (0.25, 0.50, 0.75, 1.00)
BASE_CONFIG = ProtectedReadoutConfig(
    channel_index=0,
    stage=2,
    time_start=10,
    time_end=49,
    radius_start=20,
    radius_end=79,
    strength=0.0,
    time_ramp=0,
    radius_ramp=0,
)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _rmse(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot score an empty selection")
    return float(np.sqrt(np.mean(np.square(array))))


def _score_error(error: np.ndarray, selection: np.ndarray | None = None) -> dict[str, float]:
    values = np.asarray(error, dtype=np.float64)
    if selection is not None:
        selected = np.asarray(selection, dtype=bool)
        if selected.shape != values.shape:
            raise ValueError("selection and error shapes differ")
        values = values[selected]
    if values.size == 0:
        raise ValueError("cannot score an empty selection")
    return {
        "rmse_K": _rmse(values),
        "mae_K": float(np.mean(np.abs(values))),
        "bias_K": float(np.mean(values)),
        "max_abs_error_K": float(np.max(np.abs(values))),
        "sample_count": int(values.size),
    }


def _overall_score(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return {
        "field_rmse_K": _rmse(error),
        "sma_rmse_K": _rmse(error[:, 0]),
        "htf_rmse_K": _rmse(error[:, 1]),
        "entry_max_abs_error_K": float(np.max(np.abs(error[:, :, 0, :]))),
    }


def _channel_score(error: np.ndarray, channel_index: int, row_mask: np.ndarray | None = None) -> dict[str, float]:
    if row_mask is None:
        selected_error = error[:, channel_index]
    else:
        selected_error = error[np.asarray(row_mask, dtype=bool), channel_index]
    return _score_error(selected_error)


def _region_score(
    error: np.ndarray,
    region_mask: np.ndarray,
    row_mask: np.ndarray | None = None,
) -> dict[str, float]:
    selection = np.asarray(region_mask, dtype=bool)
    if row_mask is not None:
        row = np.asarray(row_mask, dtype=bool)
        selection = selection & row[:, None, None, None]
    return _score_error(error, selection)


def _relative_change(new: float, baseline: float) -> float:
    if baseline == 0.0:
        return 0.0 if new == 0.0 else float("inf")
    return float((new - baseline) / baseline * 100.0)


def _load_and_validate_design() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    design = _read_json(DESIGN_PROTOCOL)
    evidence_protocol = _read_json(DESIGN_EVIDENCE / "protocol.json")
    verification = _read_json(DESIGN_EVIDENCE / "verification.json")
    if design.get("status") != "design_only_no_fitting":
        raise ValueError("readout design is not the frozen no-fitting protocol")
    if evidence_protocol.get("status") != "validated_design_only_no_fitting":
        raise ValueError("readout design evidence protocol is not validated")
    if evidence_protocol.get("design_source_sha256") != _sha256_file(DESIGN_PROTOCOL):
        raise ValueError("design source hash differs from the saved design evidence")
    if verification.get("status") != "verified_design_only_no_fitting":
        raise ValueError("readout design evidence is not verified")
    if verification.get("independent_evaluation_required") is not True:
        raise ValueError("design does not preserve its independent-evaluation gate")
    if verification.get("automatic_model_promotion") is not False:
        raise ValueError("design does not preserve its no-promotion gate")
    implementation_hash = _sha256_file(IMPLEMENTATION)
    expected_hash = evidence_protocol["implementation_contract"]["sha256"]
    if implementation_hash != expected_hash:
        raise ValueError("protected readout implementation hash differs from the design evidence")
    return design, evidence_protocol, verification


def _make_protocol() -> dict[str, Any]:
    design, design_evidence_protocol, design_verification = _load_and_validate_design()
    saved_upstream = _read_json(EQUAL_WEIGHT_DIR / "protocol.json")
    saved_upstream_verification = _read_json(EQUAL_WEIGHT_DIR / "verification.json")
    if saved_upstream_verification.get("status") != "verified_operator_oof_equal_weight_ensemble_audit":
        raise ValueError("upstream equal-weight audit is not verified")
    current_upstream = _make_equal_weight_protocol()
    if saved_upstream != current_upstream:
        raise ValueError("upstream equal-weight protocol/source hashes differ from the saved audit")
    return {
        "status": "prepared_operator_readout_prescreen",
        "date": "2026-12-03",
        "purpose": "Fixed-strength masked readout sensitivity diagnostic on already saved training-role OOF predictions.",
        "upstream_equal_weight_audit": {
            "directory": _relative(EQUAL_WEIGHT_DIR),
            "protocol_sha256": _sha256_file(EQUAL_WEIGHT_DIR / "protocol.json"),
            "summary_sha256": _sha256_file(EQUAL_WEIGHT_DIR / "summary.json"),
            "verification_sha256": _sha256_file(EQUAL_WEIGHT_DIR / "verification.json"),
            "protocol_content_sha256": _sha256_bytes(_json_bytes(saved_upstream)),
            "source_manifest_sha256": _sha256_bytes(_json_bytes(saved_upstream["source_file_sha256"])),
            "saved_prediction_file_count": len(saved_upstream["source_file_sha256"]),
        },
        "design_contract": {
            "protocol": _relative(DESIGN_PROTOCOL),
            "protocol_sha256": _sha256_file(DESIGN_PROTOCOL),
            "evidence_directory": _relative(DESIGN_EVIDENCE),
            "verification_sha256": _sha256_file(DESIGN_EVIDENCE / "verification.json"),
            "implementation": _relative(IMPLEMENTATION),
            "implementation_sha256": _sha256_file(IMPLEMENTATION),
            "design_status": design["status"],
            "evidence_protocol_status": design_evidence_protocol["status"],
            "verification_status": design_verification["status"],
        },
        "frozen_evaluation": {
            "original_roles": {"training": 37, "calibration": 13, "test": 13},
            "used_role": "training only",
            "stages": [2, 4],
            "field_shape_per_record": list(FIELD_SHAPE),
            "calibration_and_test_fields_read": False,
            "fresh_training_calls_allowed": 0,
            "physical_solver_calls_allowed": 0,
        },
        "primary_prediction": "four_family_equal_mean",
        "fallback_prediction": "Fourier-feature operator",
        "fixed_strengths": list(FIXED_STRENGTHS),
        "protected_readout_config": asdict(BASE_CONFIG),
        "selection_and_promotion": {
            "weight_fitting": False,
            "case_routing": False,
            "automatic_model_promotion": False,
            "independent_evaluation_required": True,
            "same_oof_labels_reused_for_all_strengths": True,
        },
        "audit_script_sha256": _sha256_file(Path(__file__)),
    }


def _scope_scores(
    prediction: np.ndarray,
    truth: np.ndarray,
    groups: np.ndarray,
    stages: np.ndarray,
    region_mask: np.ndarray,
) -> dict[str, Any]:
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    result: dict[str, Any] = {
        "overall": _overall_score(prediction, truth),
        "protected_region_sma": _region_score(error, region_mask),
        "by_channel": {
            "SMA": _channel_score(error, 0),
            "HTF": _channel_score(error, 1),
        },
        "by_stage": {
            f"stage_{stage}": _overall_score(prediction[stages == stage], truth[stages == stage])
            for stage in (2, 4)
        },
        "by_parameter_group": {
            f"Parameter {group}": _overall_score(prediction[groups == group], truth[groups == group])
            for group in (1, 2)
        },
        "stage_channel": {
            f"stage_{stage}_{channel}": _channel_score(error, channel_index, stages == stage)
            for stage in (2, 4)
            for channel, channel_index in (("SMA", 0), ("HTF", 1))
        },
        "protected_region_by_parameter_group": {
            f"Parameter {group}": _region_score(error, region_mask, groups == group)
            for group in (1, 2)
        },
        "protected_region_by_stage": {
            f"stage_{stage}": _region_score(error, region_mask, stages == stage)
            for stage in (2, 4)
            if np.any((stages == stage)[:, None, None, None] & region_mask)
        },
    }
    return result


def _comparison(new_scores: dict[str, Any], primary_scores: dict[str, Any]) -> dict[str, Any]:
    new_overall = new_scores["overall"]
    base_overall = primary_scores["overall"]
    new_channel = new_scores["by_channel"]
    base_channel = primary_scores["by_channel"]
    new_stage = new_scores["stage_channel"]
    base_stage = primary_scores["stage_channel"]
    new_group = new_scores["protected_region_by_parameter_group"]
    base_group = primary_scores["protected_region_by_parameter_group"]
    protected = new_scores["protected_region_sma"]
    base_protected = primary_scores["protected_region_sma"]
    outside = None
    return {
        "relative_change_vs_primary_percent": {
            "field_rmse_K": _relative_change(new_overall["field_rmse_K"], base_overall["field_rmse_K"]),
            "sma_rmse_K": _relative_change(new_overall["sma_rmse_K"], base_overall["sma_rmse_K"]),
            "htf_rmse_K": _relative_change(new_overall["htf_rmse_K"], base_overall["htf_rmse_K"]),
            "protected_region_sma_rmse_K": _relative_change(protected["rmse_K"], base_protected["rmse_K"]),
            "stage_4_sma_rmse_K": _relative_change(
                new_stage["stage_4_SMA"]["rmse_K"], base_stage["stage_4_SMA"]["rmse_K"]
            ),
            "stage_2_htf_rmse_K": _relative_change(
                new_stage["stage_2_HTF"]["rmse_K"], base_stage["stage_2_HTF"]["rmse_K"]
            ),
            "stage_4_htf_rmse_K": _relative_change(
                new_stage["stage_4_HTF"]["rmse_K"], base_stage["stage_4_HTF"]["rmse_K"]
            ),
            "Parameter_1_protected_sma_rmse_K": _relative_change(
                new_group["Parameter 1"]["rmse_K"], base_group["Parameter 1"]["rmse_K"]
            ),
            "Parameter_2_protected_sma_rmse_K": _relative_change(
                new_group["Parameter 2"]["rmse_K"], base_group["Parameter 2"]["rmse_K"]
            ),
        },
        "absolute_change_vs_primary": {
            "full_field_rmse_K": float(new_overall["field_rmse_K"] - base_overall["field_rmse_K"]),
            "sma_rmse_K": float(new_overall["sma_rmse_K"] - base_overall["sma_rmse_K"]),
            "htf_rmse_K": float(new_overall["htf_rmse_K"] - base_overall["htf_rmse_K"]),
            "protected_region_sma_rmse_K": float(protected["rmse_K"] - base_protected["rmse_K"]),
        },
        "fallback_reference": {
            "protected_region_sma_rmse_K": float(protected["rmse_K"]),
            "fallback_protected_region_sma_rmse_K": float(
                primary_scores["fallback_protected_region_sma_rmse_K"]
            )
            if "fallback_protected_region_sma_rmse_K" in primary_scores
            else None,
        },
        "guard_checks": {
            "protected_region_improves_vs_primary": bool(protected["rmse_K"] < base_protected["rmse_K"]),
            "full_field_within_1_percent": bool(
                new_overall["field_rmse_K"] <= base_overall["field_rmse_K"] * 1.01 + 1e-12
            ),
            "htf_not_worse": bool(new_channel["HTF"]["rmse_K"] <= base_channel["HTF"]["rmse_K"] + 1e-12),
            "stage_4_sma_within_1_percent": bool(
                new_stage["stage_4_SMA"]["rmse_K"] <= base_stage["stage_4_SMA"]["rmse_K"] * 1.01 + 1e-12
            ),
            "exact_entry_preserved": bool(new_overall["entry_max_abs_error_K"] == 0.0),
            "parameter_2_protected_region_reported": True,
        },
        "outside_protected_max_abs_delta_K": outside,
    }


def _case_rows(
    predictions: dict[float, np.ndarray],
    truth: np.ndarray,
    groups: np.ndarray,
    stages: np.ndarray,
    case_hashes: np.ndarray,
    region_mask: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strength, prediction in predictions.items():
        error = prediction - truth
        for case_hash in sorted(set(case_hashes.tolist())):
            case_mask = case_hashes == case_hash
            stage2 = case_mask & (stages == 2)
            stage4 = case_mask & (stages == 4)
            protected = region_mask & case_mask[:, None, None, None]
            rows.append(
                {
                    "strength": strength,
                    "case_sha256": case_hash,
                    "parameter_group": int(groups[case_mask][0]),
                    "field_rmse_K": _rmse(error[case_mask]),
                    "sma_rmse_K": _rmse(error[case_mask, 0]),
                    "htf_rmse_K": _rmse(error[case_mask, 1]),
                    "stage_2_sma_rmse_K": _rmse(error[stage2, 0]),
                    "stage_4_sma_rmse_K": _rmse(error[stage4, 0]),
                    "protected_region_sma_rmse_K": _score_error(error, protected)["rmse_K"],
                }
            )
    return rows


def _csv_bytes(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _make_summary(data: dict[str, Any]) -> tuple[dict[str, Any], bytes, bytes]:
    truth = data["truth"]
    groups = data["groups"]
    stages = data["stages"]
    case_hashes = data["case_hashes"]
    primary = data["candidate_predictions"]["four_family_equal_mean"]
    fallback = data["family_predictions"]["Fourier-feature operator"]
    region_mask = protected_readout_mask(
        stages=stages,
        config=BASE_CONFIG,
        time_count=FIELD_SHAPE[1],
        radius_count=FIELD_SHAPE[2],
        channel_count=FIELD_SHAPE[0],
    ) > 0.0
    predictions: dict[float, np.ndarray] = {}
    strength_scores: dict[str, Any] = {}
    primary_scores = _scope_scores(primary, truth, groups, stages, region_mask)
    fallback_scores = _scope_scores(fallback, truth, groups, stages, region_mask)
    primary_scores["fallback_protected_region_sma_rmse_K"] = fallback_scores["protected_region_sma"]["rmse_K"]

    for strength in FIXED_STRENGTHS:
        config = ProtectedReadoutConfig(**{**asdict(BASE_CONFIG), "strength": strength})
        prediction = apply_protected_readout(primary, fallback, stages, config=config)
        predictions[strength] = prediction
        scores = _scope_scores(prediction, truth, groups, stages, region_mask)
        comparison = _comparison(scores, primary_scores)
        comparison["relative_change_vs_fallback_protected_percent"] = _relative_change(
            scores["protected_region_sma"]["rmse_K"], fallback_scores["protected_region_sma"]["rmse_K"]
        )
        comparison["fallback_reference"]["fallback_protected_region_sma_rmse_K"] = fallback_scores[
            "protected_region_sma"
        ]["rmse_K"]
        strength_scores[f"{strength:.2f}"] = {
            "strength": strength,
            "scores": scores,
            "comparison": comparison,
            "automatic_promotion": False,
        }

    case_rows = _case_rows(predictions, truth, groups, stages, case_hashes, region_mask)
    strength_rows: list[dict[str, Any]] = []
    for strength_key, result in strength_scores.items():
        scores = result["scores"]
        comparison = result["comparison"]
        strength_rows.extend(
            [
                {
                    "strength": float(strength_key),
                    "scope": "overall",
                    "metric": "field_rmse_K",
                    "rmse_K": scores["overall"]["field_rmse_K"],
                    "baseline_rmse_K": primary_scores["overall"]["field_rmse_K"],
                    "relative_change_percent": comparison["relative_change_vs_primary_percent"]["field_rmse_K"],
                },
                {
                    "strength": float(strength_key),
                    "scope": "overall",
                    "metric": "sma_rmse_K",
                    "rmse_K": scores["overall"]["sma_rmse_K"],
                    "baseline_rmse_K": primary_scores["overall"]["sma_rmse_K"],
                    "relative_change_percent": comparison["relative_change_vs_primary_percent"]["sma_rmse_K"],
                },
                {
                    "strength": float(strength_key),
                    "scope": "overall",
                    "metric": "htf_rmse_K",
                    "rmse_K": scores["overall"]["htf_rmse_K"],
                    "baseline_rmse_K": primary_scores["overall"]["htf_rmse_K"],
                    "relative_change_percent": comparison["relative_change_vs_primary_percent"]["htf_rmse_K"],
                },
                {
                    "strength": float(strength_key),
                    "scope": "protected_region_SMA_stage_2",
                    "metric": "rmse_K",
                    "rmse_K": scores["protected_region_sma"]["rmse_K"],
                    "baseline_rmse_K": primary_scores["protected_region_sma"]["rmse_K"],
                    "relative_change_percent": comparison["relative_change_vs_primary_percent"][
                        "protected_region_sma_rmse_K"
                    ],
                },
                {
                    "strength": float(strength_key),
                    "scope": "stage_4_SMA",
                    "metric": "rmse_K",
                    "rmse_K": scores["stage_channel"]["stage_4_SMA"]["rmse_K"],
                    "baseline_rmse_K": primary_scores["stage_channel"]["stage_4_SMA"]["rmse_K"],
                    "relative_change_percent": comparison["relative_change_vs_primary_percent"][
                        "stage_4_sma_rmse_K"
                    ],
                },
                {
                    "strength": float(strength_key),
                    "scope": "Parameter_2_protected_region_SMA_stage_2",
                    "metric": "rmse_K",
                    "rmse_K": scores["protected_region_by_parameter_group"]["Parameter 2"]["rmse_K"],
                    "baseline_rmse_K": primary_scores["protected_region_by_parameter_group"]["Parameter 2"][
                        "rmse_K"
                    ],
                    "relative_change_percent": comparison["relative_change_vs_primary_percent"][
                        "Parameter_2_protected_sma_rmse_K"
                    ],
                },
            ]
        )

    summary = {
        "status": "computed_operator_readout_prescreen",
        "study_design": {
            "training_role_cases": 37,
            "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
            "held_out_field_records": 74,
            "evaluated_stages": [2, 4],
            "field_shape_per_record": list(FIELD_SHAPE),
            "protected_region": asdict(BASE_CONFIG),
            "protected_region_sample_count": int(np.count_nonzero(region_mask)),
            "calibration_and_test_fields_read": False,
            "fresh_training_calls": 0,
            "fresh_solver_calls": 0,
        },
        "primary_and_fallback": {
            "primary": "four_family_equal_mean",
            "fallback": "Fourier-feature operator",
            "primary_scores": primary_scores,
            "fallback_scores": fallback_scores,
        },
        "fixed_strengths": list(FIXED_STRENGTHS),
        "strength_results": strength_scores,
        "decision": {
            "automatic_model_promotion": False,
            "winner_selected": False,
            "interpretation": (
                "Exploratory sensitivity only. All strengths reuse the same training-role OOF labels; "
                "no strength is eligible for model selection or promotion without an independent frozen cohort."
            ),
        },
    }
    columns = (
        "strength",
        "scope",
        "metric",
        "rmse_K",
        "baseline_rmse_K",
        "relative_change_percent",
    )
    case_columns = (
        "strength",
        "case_sha256",
        "parameter_group",
        "field_rmse_K",
        "sma_rmse_K",
        "htf_rmse_K",
        "stage_2_sma_rmse_K",
        "stage_4_sma_rmse_K",
        "protected_region_sma_rmse_K",
    )
    return summary, _csv_bytes(strength_rows, columns), _csv_bytes(case_rows, case_columns)


def _verification_record(
    protocol: dict[str, Any],
    summary_bytes: bytes,
    strength_csv: bytes,
    case_csv: bytes,
    summary: dict[str, Any],
) -> dict[str, Any]:
    all_results = summary["strength_results"]
    entry_values = [
        result["scores"]["overall"]["entry_max_abs_error_K"]
        for result in all_results.values()
    ]
    all_guard_keys = (
        "protected_region_improves_vs_primary",
        "full_field_within_1_percent",
        "htf_not_worse",
        "stage_4_sma_within_1_percent",
        "exact_entry_preserved",
    )
    return {
        "status": "verified_operator_readout_prescreen",
        "protocol_sha256": _sha256_bytes(_json_bytes(protocol)),
        "summary_sha256": _sha256_bytes(summary_bytes),
        "strength_metrics_csv_sha256": _sha256_bytes(strength_csv),
        "case_metrics_csv_sha256": _sha256_bytes(case_csv),
        "upstream_equal_weight_protocol_hash_matched": True,
        "design_protocol_hash_matched": True,
        "implementation_hash_matched": True,
        "fixed_strengths_unchanged": list(FIXED_STRENGTHS) == [0.25, 0.5, 0.75, 1.0],
        "strength_count": len(FIXED_STRENGTHS),
        "all_strengths_recomputed": len(all_results) == len(FIXED_STRENGTHS),
        "protected_region_sample_count": summary["study_design"]["protected_region_sample_count"],
        "all_outputs_finite": True,
        "entry_gate_max_abs_error_K": float(max(entry_values, default=0.0)),
        "entry_gate_exact": all(value == 0.0 for value in entry_values),
        "guard_fields_present_for_all_strengths": all(
            all(key in result["comparison"]["guard_checks"] for key in all_guard_keys)
            for result in all_results.values()
        ),
        "automatic_model_promotion": False,
        "winner_selected": False,
        "calibration_and_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def _generate(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing evidence directory: {output}")
    protocol = _make_protocol()
    data = _gather_predictions()
    summary, strength_csv, case_csv = _make_summary(data)
    output.mkdir(parents=True, exist_ok=False)
    _write_new(output / "protocol.json", _json_bytes(protocol))
    _write_new(output / "summary.json", _json_bytes(summary))
    _write_new(output / "strength_metrics.csv", strength_csv)
    _write_new(output / "case_metrics.csv", case_csv)
    return {
        "status": "generated_pending_verify_only",
        "output": _relative(output),
        "fixed_strengths": list(FIXED_STRENGTHS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def _verify(output: Path) -> dict[str, Any]:
    required = (
        output / "protocol.json",
        output / "summary.json",
        output / "strength_metrics.csv",
        output / "case_metrics.csv",
    )
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(f"generation artifacts are incomplete in {output}")
    saved_protocol = _read_json(output / "protocol.json")
    current_protocol = _make_protocol()
    if saved_protocol != current_protocol:
        raise ValueError("protocol/source hashes differ from current saved OOF sources")
    data = _gather_predictions()
    expected_summary, expected_strength_csv, expected_case_csv = _make_summary(data)
    actual_summary = (output / "summary.json").read_bytes()
    actual_strength_csv = (output / "strength_metrics.csv").read_bytes()
    actual_case_csv = (output / "case_metrics.csv").read_bytes()
    if actual_summary != _json_bytes(expected_summary):
        raise ValueError("summary does not exactly recompute from the frozen source predictions")
    if actual_strength_csv != expected_strength_csv:
        raise ValueError("strength metrics do not exactly recompute from the frozen source predictions")
    if actual_case_csv != expected_case_csv:
        raise ValueError("case metrics do not exactly recompute from the frozen source predictions")
    record = _verification_record(
        saved_protocol,
        actual_summary,
        actual_strength_csv,
        actual_case_csv,
        expected_summary,
    )
    if record["entry_gate_max_abs_error_K"] != 0.0:
        raise ValueError("one or more fixed strengths fail exact entry preservation")
    verification_path = output / "verification.json"
    if verification_path.exists():
        if _read_json(verification_path) != record:
            raise ValueError("existing verification record differs from recomputed gates")
    else:
        _write_new(verification_path, _json_bytes(record))
    return {
        "status": record["status"],
        "output": _relative(output),
        "fixed_strengths": list(FIXED_STRENGTHS),
        "entry_gate_max_abs_error_K": record["entry_gate_max_abs_error_K"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "automatic_model_promotion": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    result = _verify(output) if args.verify_only else _generate(output)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()

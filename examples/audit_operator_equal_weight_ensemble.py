"""Audit fixed-weight WP4 operator ensembles from saved training-role OOF fields.

This analysis reads only already saved validation predictions. It does not open
the dataset archive, fit ensemble weights, train models, or call a physical
solver. Results are exploratory because an earlier pilot inspected convex
weights against the same OOF labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OPERATOR_RUN = ROOT / "evidence/local_studies/operator_training_cohort_case_cv_20261202_r1"
FNO_RUN = ROOT / "evidence/local_studies/fno2d_training_role_case_cv_20261202_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1"
FOLDS = tuple(range(1, 7))
SEEDS = ("20261121", "20261122", "20261123")
FIELD_SHAPE = (2, 50, 101)

FAMILIES = {
    "Dense MLP": (OPERATOR_RUN, "neural/dense_mlp"),
    "DeepONet": (OPERATOR_RUN, "neural/deeponet"),
    "Fourier-feature operator": (OPERATOR_RUN, "neural/fourier_feature_operator"),
    "FNO2D": (FNO_RUN, "neural/fno2d"),
}
FAMILY_CANDIDATES = {
    "three_family_equal_mean": (
        "Dense MLP",
        "DeepONet",
        "Fourier-feature operator",
    ),
    "four_family_equal_mean": (
        "Dense MLP",
        "DeepONet",
        "Fourier-feature operator",
        "FNO2D",
    ),
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _source_paths() -> list[Path]:
    paths = [
        OPERATOR_RUN / "protocol.json",
        OPERATOR_RUN / "summary.json",
        OPERATOR_RUN / "verification.json",
        FNO_RUN / "protocol.json",
        FNO_RUN / "summary.json",
        FNO_RUN / "verification.json",
    ]
    for fold in FOLDS:
        paths.append(OPERATOR_RUN / "pod_ridge" / f"fold_{fold:02d}" / "validation_predictions.npz")
        for _, (run_root, branch) in FAMILIES.items():
            for seed in SEEDS:
                paths.append(
                    run_root / branch / f"fold_{fold:02d}" / f"seed_{seed}" / "validation_predictions.npz"
                )
    return paths


def _source_manifest() -> dict[str, str]:
    result: dict[str, str] = {}
    for path in _source_paths():
        if not path.is_file():
            raise FileNotFoundError(f"required saved OOF input is missing: {_relative(path)}")
        result[_relative(path)] = _sha256_file(path)
    return dict(sorted(result.items()))


def _fold_holdouts(protocol: dict[str, Any]) -> list[list[str]]:
    assignment = protocol.get("fold_assignment")
    if not isinstance(assignment, list) or len(assignment) != len(FOLDS):
        raise ValueError("source protocol does not contain six frozen folds")
    result: list[list[str]] = []
    for expected_fold, record in zip(FOLDS, assignment, strict=True):
        if int(record.get("fold", -1)) != expected_fold:
            raise ValueError("source fold numbering is not the expected 1–6 order")
        values = sorted(str(row["case_sha256"]) for row in record["validation_cases"])
        if not values or len(values) != len(set(values)):
            raise ValueError(f"fold {expected_fold} has an empty or duplicated holdout list")
        result.append(values)
    return result


def _check_source_protocols() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    operator_protocol = _read_json(OPERATOR_RUN / "protocol.json")
    operator_summary = _read_json(OPERATOR_RUN / "summary.json")
    operator_verification = _read_json(OPERATOR_RUN / "verification.json")
    fno_protocol = _read_json(FNO_RUN / "protocol.json")
    fno_summary = _read_json(FNO_RUN / "summary.json")
    fno_verification = _read_json(FNO_RUN / "verification.json")

    if operator_verification.get("status") != "verified_training_role_operator_case_cv":
        raise ValueError("the matched operator source run is not verified")
    if fno_verification.get("status") != "verified_training_role_fno2d_case_cv":
        raise ValueError("the matched FNO2D source run is not verified")
    if operator_verification.get("calibration_and_test_fields_read") is not False:
        raise ValueError("the operator source audit does not certify sealed calibration/test fields")
    if fno_verification.get("calibration_and_test_fields_read") is not False:
        raise ValueError("the FNO2D source audit does not certify sealed calibration/test fields")
    if int(operator_verification.get("fresh_solver_calls", -1)) != 0:
        raise ValueError("the operator source audit records a solver call")
    if int(fno_verification.get("fresh_solver_calls", -1)) != 0:
        raise ValueError("the FNO2D source audit records a solver call")
    if int(operator_verification.get("fresh_training_calls", -1)) != 0:
        raise ValueError("the operator source audit records a fresh training call")
    if int(fno_verification.get("fresh_training_calls", -1)) != 0:
        raise ValueError("the FNO2D source audit records a fresh training call")

    operator_hash = operator_protocol["data_contract"]["dataset_source_content_sha256"]
    fno_hash = fno_protocol["data_contract"]["dataset_source_content_sha256"]
    if operator_hash != fno_hash:
        raise ValueError("the saved runs bind to different dataset content")
    operator_folds = _fold_holdouts(operator_protocol)
    fno_folds = _fold_holdouts(fno_protocol)
    if operator_folds != fno_folds:
        raise ValueError("the saved runs do not share identical case-level fold holdouts")
    all_holdouts = [case_hash for fold in operator_folds for case_hash in fold]
    if len(all_holdouts) != 37 or len(set(all_holdouts)) != 37:
        raise ValueError("the frozen OOF folds do not cover exactly 37 unique training cases")

    return (
        operator_protocol,
        operator_summary,
        fno_protocol,
        fno_summary,
    )


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"prediction", "truth", "parameter_group", "case_sha256", "stage"}
        if not required.issubset(archive.files):
            raise ValueError(f"saved prediction is missing required arrays: {_relative(path)}")
        result = {key: archive[key].copy() for key in required}
    if result["prediction"].shape != (len(result["case_sha256"]), *FIELD_SHAPE):
        raise ValueError(f"unexpected prediction shape: {_relative(path)}")
    if result["truth"].shape != result["prediction"].shape:
        raise ValueError(f"truth/prediction shape mismatch: {_relative(path)}")
    return result


def _assert_aligned(reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray], label: str) -> None:
    for key in ("truth", "parameter_group", "case_sha256", "stage"):
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"OOF {key} alignment differs for {label}")
    if not np.isfinite(candidate["prediction"]).all():
        raise ValueError(f"non-finite OOF prediction in {label}")
    if not np.isfinite(candidate["truth"]).all():
        raise ValueError(f"non-finite OOF truth in {label}")


def _rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(error, dtype=np.float64)))))


def _score(
    prediction: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    if mask is None:
        mask = np.ones(len(truth), dtype=bool)
    error = prediction[mask] - truth[mask]
    entry_error = np.abs(error[:, :, 0, :])
    return {
        "field_rmse_K": _rmse(error),
        "sma_rmse_K": _rmse(error[:, 0]),
        "htf_rmse_K": _rmse(error[:, 1]),
        "entry_max_abs_error_K": float(entry_error.max(initial=0.0)),
    }


def _gather_predictions() -> dict[str, Any]:
    family_by_fold: dict[str, list[np.ndarray]] = {name: [] for name in FAMILIES}
    pods: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    stages: list[np.ndarray] = []
    hashes: list[np.ndarray] = []
    fold_by_hash: dict[str, int] = {}
    source_entry_errors: dict[str, float] = {}

    for fold in FOLDS:
        pod_path = OPERATOR_RUN / "pod_ridge" / f"fold_{fold:02d}" / "validation_predictions.npz"
        reference = _load_npz(pod_path)
        reference_hashes = [str(value) for value in reference["case_sha256"]]
        unique_fold_hashes = set(reference_hashes)
        for case_hash in unique_fold_hashes:
            if case_hash in fold_by_hash:
                raise ValueError(f"case {case_hash} appears in more than one held-out fold")
            fold_by_hash[case_hash] = fold

        pods.append(reference["prediction"])
        truths.append(reference["truth"])
        groups.append(reference["parameter_group"])
        stages.append(reference["stage"])
        hashes.append(reference["case_sha256"])
        source_entry_errors[f"POD/Ridge/fold_{fold:02d}"] = _score(
            reference["prediction"], reference["truth"]
        )["entry_max_abs_error_K"]

        for family, (run_root, branch) in FAMILIES.items():
            seed_predictions: list[np.ndarray] = []
            for seed in SEEDS:
                path = run_root / branch / f"fold_{fold:02d}" / f"seed_{seed}" / "validation_predictions.npz"
                candidate = _load_npz(path)
                label = f"{family}/fold_{fold:02d}/seed_{seed}"
                _assert_aligned(reference, candidate, label)
                source_entry_errors[label] = _score(
                    candidate["prediction"], candidate["truth"]
                )["entry_max_abs_error_K"]
                seed_predictions.append(candidate["prediction"])
            family_prediction = np.mean(np.stack(seed_predictions, axis=0), axis=0, dtype=np.float64)
            family_by_fold[family].append(family_prediction)

    truth = np.concatenate(truths, axis=0)
    parameter_group = np.concatenate(groups, axis=0).astype(np.int64, copy=False)
    stage = np.concatenate(stages, axis=0).astype(np.int64, copy=False)
    case_hash = np.concatenate(hashes, axis=0).astype("U64", copy=False)
    pod_prediction = np.concatenate(pods, axis=0)
    family_predictions = {
        name: np.concatenate(rows, axis=0)
        for name, rows in family_by_fold.items()
    }

    if len(truth) != 74 or set(stage.tolist()) != {2, 4}:
        raise ValueError("saved predictions must contain 74 held-out records at stages 2 and 4")
    unique_case_hashes = sorted(set(case_hash.tolist()))
    if len(unique_case_hashes) != 37:
        raise ValueError("saved predictions do not contain exactly 37 unique cases")
    counts_by_case = Counter(case_hash.tolist())
    if any(counts_by_case[value] != 2 for value in unique_case_hashes):
        raise ValueError("each held-out case must have exactly two stage records")

    group_by_case: dict[str, int] = {}
    stage_by_case: dict[str, set[int]] = defaultdict(set)
    for case, group, stage_value in zip(case_hash.tolist(), parameter_group.tolist(), stage.tolist(), strict=True):
        if case in group_by_case and group_by_case[case] != group:
            raise ValueError("one OOF case is assigned to multiple parameter groups")
        group_by_case[case] = int(group)
        stage_by_case[case].add(int(stage_value))
    group_counts = Counter(group_by_case.values())
    if group_counts != Counter({1: 31, 2: 6}):
        raise ValueError(f"unexpected held-out group counts: {dict(group_counts)}")
    if any(stage_by_case[case] != {2, 4} for case in unique_case_hashes):
        raise ValueError("each held-out case must have one record at each evaluated stage")

    candidate_predictions: dict[str, np.ndarray] = {}
    for candidate_name, included_families in FAMILY_CANDIDATES.items():
        candidate_predictions[candidate_name] = np.mean(
            np.stack([family_predictions[name] for name in included_families], axis=0),
            axis=0,
            dtype=np.float64,
        )

    all_predictions = {"POD/Ridge": pod_prediction, **family_predictions, **candidate_predictions}
    entry_errors = {
        name: _score(prediction, truth)["entry_max_abs_error_K"]
        for name, prediction in all_predictions.items()
    }
    return {
        "truth": truth,
        "groups": parameter_group,
        "stages": stage,
        "case_hashes": case_hash,
        "fold_by_hash": fold_by_hash,
        "group_by_case": group_by_case,
        "pod_prediction": pod_prediction,
        "family_predictions": family_predictions,
        "candidate_predictions": candidate_predictions,
        "source_entry_errors": source_entry_errors,
        "entry_errors": entry_errors,
    }


def _case_scores(
    predictions: dict[str, np.ndarray],
    truth: np.ndarray,
    case_hashes: np.ndarray,
    group_by_case: dict[str, int],
    fold_by_hash: dict[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case_hash in sorted(set(case_hashes.tolist())):
        mask = case_hashes == case_hash
        for name, prediction in predictions.items():
            error = prediction[mask] - truth[mask]
            rows.append(
                {
                    "case_sha256": case_hash,
                    "fold": fold_by_hash[case_hash],
                    "parameter_group": group_by_case[case_hash],
                    "prediction_set": name,
                    "field_rmse_K": _rmse(error),
                    "sma_rmse_K": _rmse(error[:, 0]),
                    "htf_rmse_K": _rmse(error[:, 1]),
                }
            )
    return rows


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    columns = (
        "case_sha256",
        "fold",
        "parameter_group",
        "prediction_set",
        "field_rmse_K",
        "sma_rmse_K",
        "htf_rmse_K",
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _relative_changes(candidate: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(100.0 * (candidate[metric] / baseline[metric] - 1.0))
        for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
    }


def _comparison_by_case(
    candidate: np.ndarray,
    baseline: np.ndarray,
    truth: np.ndarray,
    case_hashes: np.ndarray,
    group_by_case: dict[str, int],
) -> dict[str, Any]:
    deltas: dict[str, float] = {}
    for case_hash in sorted(set(case_hashes.tolist())):
        mask = case_hashes == case_hash
        candidate_rmse = _rmse(candidate[mask] - truth[mask])
        baseline_rmse = _rmse(baseline[mask] - truth[mask])
        deltas[case_hash] = candidate_rmse - baseline_rmse

    def describe(selected: list[str]) -> dict[str, Any]:
        values = np.asarray([deltas[case_hash] for case_hash in selected], dtype=np.float64)
        return {
            "case_count": int(len(values)),
            "improved_cases": int(np.count_nonzero(values < 0.0)),
            "unchanged_cases": int(np.count_nonzero(values == 0.0)),
            "worsened_cases": int(np.count_nonzero(values > 0.0)),
            "median_case_rmse_change_K": float(np.median(values)),
            "mean_case_rmse_change_K": float(np.mean(values)),
        }

    all_cases = sorted(deltas)
    return {
        "overall": describe(all_cases),
        "by_parameter_group": {
            str(group): describe([case for case in all_cases if group_by_case[case] == group])
            for group in (1, 2)
        },
    }


def _make_summary(data: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    truth = data["truth"]
    groups = data["groups"]
    stages = data["stages"]
    case_hashes = data["case_hashes"]
    group_by_case = data["group_by_case"]
    fold_by_hash = data["fold_by_hash"]
    family_predictions = data["family_predictions"]
    candidate_predictions = data["candidate_predictions"]

    predictions: dict[str, np.ndarray] = {
        "POD/Ridge": data["pod_prediction"],
        **family_predictions,
        **candidate_predictions,
    }

    def stratified_scores(prediction: np.ndarray) -> dict[str, Any]:
        return {
            "overall": _score(prediction, truth),
            "by_parameter_group": {
                "Parameter 1": _score(prediction, truth, groups == 1),
                "Parameter 2": _score(prediction, truth, groups == 2),
            },
            "by_stage": {
                "stage_2": _score(prediction, truth, stages == 2),
                "stage_4": _score(prediction, truth, stages == 4),
            },
        }

    scores = {name: stratified_scores(value) for name, value in predictions.items()}
    baseline = family_predictions["Fourier-feature operator"]
    comparisons = {
        name: {
            "relative_change_vs_fourier_feature_family_mean_percent": _relative_changes(
                scores[name]["overall"], scores["Fourier-feature operator"]["overall"]
            ),
            "case_level_change_vs_fourier_feature_family_mean": _comparison_by_case(
                prediction,
                baseline,
                truth,
                case_hashes,
                group_by_case,
            ),
        }
        for name, prediction in candidate_predictions.items()
    }
    case_rows = _case_scores(predictions, truth, case_hashes, group_by_case, fold_by_hash)

    summary = {
        "status": "computed_training_role_operator_oof_ensemble_audit",
        "study_design": {
            "training_role_cases": 37,
            "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
            "fold_count": 6,
            "held_out_field_records": 74,
            "evaluated_stages": [2, 4],
            "field_shape_per_record": list(FIELD_SHAPE),
            "metric": "Pooled RMSE over held-out case records, both field channels and all 50x101 grid nodes.",
            "calibration_and_test_fields_read": False,
            "fresh_training_calls": 0,
            "fresh_solver_calls": 0,
        },
        "prediction_aggregation": {
            "first_stage": "Arithmetic mean of the three saved seed predictions within each neural family and fold.",
            "candidate_stage": "Arithmetic mean across the included family means; fixed equal family weights.",
            "candidate_weights": {
                "three_family_equal_mean": {name: 1.0 / 3.0 for name in FAMILY_CANDIDATES["three_family_equal_mean"]},
                "four_family_equal_mean": {name: 1.0 / 4.0 for name in FAMILY_CANDIDATES["four_family_equal_mean"]},
            },
            "POD_Ridge_inclusion": "Reported as a separate deterministic baseline; excluded from neural family means.",
            "weight_fitting_or_case_routing": False,
        },
        "scores": scores,
        "paired_candidate_comparisons": comparisons,
        "selection_bias_and_scope": (
            "Exploratory only. A preliminary non-persisted screen inspected convex blend weights against these same OOF labels. "
            "The fixed means are useful diagnostics but do not provide an independent model-selection estimate, promotion evidence, "
            "calibration/test performance, material transfer, or physical-solver replacement evidence."
        ),
        "model_decision": "No candidate promoted; use the existing Fourier-feature operator and MLP results as the verified reference until independent evaluation is available.",
    }
    return summary, _csv_bytes(case_rows)


def _make_protocol() -> dict[str, Any]:
    operator_protocol, operator_summary, fno_protocol, fno_summary = _check_source_protocols()
    source_files = _source_manifest()
    return {
        "status": "prepared_operator_oof_ensemble_audit",
        "date": "2026-12-03",
        "purpose": "Fixed-weight arithmetic-mean diagnostic using already saved, matched training-role OOF predictions.",
        "source_runs": {
            "operator_cv": {
                "directory": _relative(OPERATOR_RUN),
                "protocol_sha256": _sha256_file(OPERATOR_RUN / "protocol.json"),
                "summary_sha256": _sha256_file(OPERATOR_RUN / "summary.json"),
                "verification_sha256": _sha256_file(OPERATOR_RUN / "verification.json"),
                "status": operator_verification_status(operator_summary),
            },
            "fno2d_cv": {
                "directory": _relative(FNO_RUN),
                "protocol_sha256": _sha256_file(FNO_RUN / "protocol.json"),
                "summary_sha256": _sha256_file(FNO_RUN / "summary.json"),
                "verification_sha256": _sha256_file(FNO_RUN / "verification.json"),
                "status": fno_verification_status(fno_summary),
            },
            "dataset_source_content_sha256": operator_protocol["data_contract"]["dataset_source_content_sha256"],
            "operator_fold_assignment_sha256": _sha256_bytes(_json_bytes(_fold_holdouts(operator_protocol))),
            "fno2d_fold_assignment_sha256": _sha256_bytes(_json_bytes(_fold_holdouts(fno_protocol))),
        },
        "frozen_evaluation": {
            "original_roles": {"training": 37, "calibration": 13, "test": 13},
            "used_role": "training only",
            "fold_count": 6,
            "seeds": list(SEEDS),
            "stages": [2, 4],
            "field_shape_per_record": list(FIELD_SHAPE),
            "calibration_and_test_fields_read": False,
            "physical_solver_calls_allowed": 0,
            "fresh_training_calls_allowed": 0,
        },
        "candidate_definitions": {
            name: {"included_families": list(families), "equal_weight_per_family": 1.0 / len(families)}
            for name, families in FAMILY_CANDIDATES.items()
        },
        "pilot_disclosure": (
            "Before this persistent audit, a non-persisted exploratory screen evaluated POD-to-neural convex weights in 0.25 increments "
            "on the same training-role OOF labels. The present analysis is therefore exploratory and cannot be used to claim independent performance or promote a model."
        ),
        "source_file_sha256": source_files,
        "audit_script_sha256": _sha256_file(Path(__file__)),
    }


def operator_verification_status(summary: dict[str, Any]) -> str:
    return str(summary.get("status", "missing"))


def fno_verification_status(summary: dict[str, Any]) -> str:
    return str(summary.get("status", "missing"))


def _verification_record(protocol: dict[str, Any], summary_bytes: bytes, case_csv: bytes, data: dict[str, Any]) -> dict[str, Any]:
    file_manifest = protocol["source_file_sha256"]
    return {
        "status": "verified_operator_oof_equal_weight_ensemble_audit",
        "protocol_sha256": _sha256_bytes(_json_bytes(protocol)),
        "source_manifest_sha256": _sha256_bytes(_json_bytes(file_manifest)),
        "source_run_verifications_passed": True,
        "source_run_count": 2,
        "saved_prediction_file_count": 78,
        "saved_prediction_files_hash_matched": len(file_manifest) == 84,
        "dataset_content_hashes_match": True,
        "fold_assignments_match": True,
        "unique_training_role_cases": 37,
        "each_case_scored_once_per_fold": True,
        "held_out_field_records": 74,
        "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
        "stage_record_counts": {"stage_2": 37, "stage_4": 37},
        "all_source_and_candidate_predictions_finite": True,
        "source_entry_gate_max_error_K": float(max(data["source_entry_errors"].values(), default=0.0)),
        "candidate_entry_gate_max_error_K": float(max(data["entry_errors"].values(), default=0.0)),
        "summary_bytes_sha256": _sha256_bytes(summary_bytes),
        "case_metrics_csv_sha256": _sha256_bytes(case_csv),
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
    protocol = _make_protocol()
    data = _gather_predictions()
    summary, case_csv = _make_summary(data)
    output.mkdir(parents=True, exist_ok=False)
    _write_new(output / "protocol.json", _json_bytes(protocol))
    _write_new(output / "summary.json", _json_bytes(summary))
    _write_new(output / "case_metrics.csv", case_csv)
    return {
        "status": "generated_pending_verify_only",
        "output": _relative(output),
        "candidate_metrics": {
            name: result["overall"]
            for name, result in summary["scores"].items()
            if name in FAMILY_CANDIDATES
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def _verify(output: Path) -> dict[str, Any]:
    required = (output / "protocol.json", output / "summary.json", output / "case_metrics.csv")
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(f"generation artifacts are incomplete in {output}")
    saved_protocol = _read_json(output / "protocol.json")
    current_protocol = _make_protocol()
    if saved_protocol != current_protocol:
        raise ValueError("protocol/source hashes differ from current saved OOF sources")

    data = _gather_predictions()
    expected_summary, expected_csv = _make_summary(data)
    actual_summary_bytes = (output / "summary.json").read_bytes()
    actual_csv = (output / "case_metrics.csv").read_bytes()
    if actual_summary_bytes != _json_bytes(expected_summary):
        raise ValueError("summary does not exactly recompute from the frozen source predictions")
    if actual_csv != expected_csv:
        raise ValueError("case-level CSV does not exactly recompute from the frozen source predictions")

    record = _verification_record(saved_protocol, actual_summary_bytes, actual_csv, data)
    if len(saved_protocol["source_file_sha256"]) != 84:
        raise ValueError("expected 84 source files (six manifests plus 78 prediction arrays)")
    if record["source_entry_gate_max_error_K"] != 0.0 or record["candidate_entry_gate_max_error_K"] != 0.0:
        raise ValueError("one or more source/candidate predictions fail exact entry preservation")
    verification_path = output / "verification.json"
    if verification_path.exists():
        if _read_json(verification_path) != record:
            raise ValueError("existing verification record differs from the recomputed gates")
    else:
        _write_new(verification_path, _json_bytes(record))
    return {
        "status": record["status"],
        "output": _relative(output),
        "verified_prediction_files": record["saved_prediction_file_count"],
        "candidate_scores": {
            name: expected_summary["scores"][name]["overall"]
            for name in FAMILY_CANDIDATES
        },
        "calibration_and_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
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

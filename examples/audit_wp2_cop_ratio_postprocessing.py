"""Audit algebraic COP postprocessing on saved train-role WP2 OOF predictions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from examples.wp2_parameter_stratified_scalar_cv import (
    DATA_PATH,
    LABEL_PATH,
    ROOT,
    read_inputs,
    row_indices,
    sha256_file,
)


SOURCE = ROOT / "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1"
FIRST_OUTPUT = ROOT / "evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2"
POLICIES = ("all_train_rows", "valid_physics_train_only")
GROUPS = {0: "All valid OOF", 1: "Parameter 1", 2: "Parameter 2"}
QCOOL_INDEX, COP_INDEX, WTOTAL_INDEX = 0, 2, 5


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    fields = [
        "case_id", "parameter_group", "fold", "training_policy", "seed_index",
        "true_COP", "direct_COP_prediction", "ratio_COP_prediction",
        "predicted_Qcool_J", "predicted_Wtotal_for_COP_J",
        "direct_COP_squared_error", "ratio_COP_squared_error",
        "ratio_minus_direct_squared_error",
    ]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _source_hashes() -> dict[str, str]:
    sources = {
        "scalar_data": DATA_PATH,
        "failure_label_reconciliation": LABEL_PATH,
        "source_protocol": SOURCE / "protocol.json",
        "source_summary": SOURCE / "summary.json",
        "source_predictions": SOURCE / "predictions.npz",
        "source_cv_script": ROOT / "examples/wp2_parameter_stratified_scalar_cv.py",
        "ensemble_architecture": ROOT / "SciML/models/v12/learning_ensemble.py",
        "audit_script": Path(__file__).resolve(),
    }
    missing = [name for name, path in sources.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required COP postprocessing sources are missing: {missing}")
    return {name: sha256_file(path) for name, path in sources.items()}


def _load() -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], list[str],
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    data = read_inputs()
    protocol = json.loads((SOURCE / "protocol.json").read_text(encoding="utf-8"))
    source_summary = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    with np.load(SOURCE / "predictions.npz", allow_pickle=False) as archive:
        saved = {name: archive[name].copy() for name in archive.files}

    if source_summary.get("status") != "completed_wp2_parameter_stratified_train_role_cv":
        raise ValueError("The source training-role CV is not marked complete")
    if int(source_summary.get("neural_fit_count", -1)) != 24:
        raise ValueError("Unexpected neural-fit count in the source summary")
    required = {"case_ids", "fold", "parameter_group", "truth", "mlp_by_policy_seed"}
    if not required.issubset(saved):
        raise ValueError(f"Saved predictions are missing fields: {sorted(required - set(saved))}")

    case_ids = saved["case_ids"].astype(str).tolist()
    groups = saved["parameter_group"].astype(int)
    folds = saved["fold"].astype(int)
    truth = np.asarray(saved["truth"], dtype=float)
    predictions = np.asarray(saved["mlp_by_policy_seed"], dtype=float)
    if len(case_ids) != 29 or len(set(case_ids)) != 29:
        raise ValueError("Expected 29 unique valid train-role OOF cases")
    if (truth.shape, predictions.shape, groups.shape, folds.shape) != ((29, 6), (2, 3, 29, 6), (29,), (29,)):
        raise ValueError("Unexpected shape in the frozen WP2 OOF prediction bundle")
    if not all(np.isfinite(values).all() for values in (truth, predictions)):
        raise ValueError("Truth or predictions contain a non-finite value")

    source_indices = row_indices(data, case_ids)
    if not np.array_equal(data["split"][source_indices], np.full(29, "train")):
        raise ValueError("A scored case is outside the original training role")
    if not all(data["labels"][case_id] == "valid_physics_case" for case_id in case_ids):
        raise ValueError("A scored case does not have a reconciled valid-physics label")
    if not np.array_equal(truth, data["y"][source_indices]):
        raise ValueError("Saved truth differs from the scalar source data")
    if not np.array_equal(groups, data["groups"][source_indices]):
        raise ValueError("Saved parameter-group assignments differ from the scalar source")
    if {int(group): int(np.sum(groups == group)) for group in np.unique(groups)} != {1: 25, 2: 4}:
        raise ValueError("Expected 25 Parameter 1 and four Parameter 2 cases")

    fold_by_case: dict[str, int] = {}
    for fold_record in protocol["folding"]["folds"]:
        fold_number = int(fold_record["fold"])
        for case_id in fold_record["validation_case_ids"]:
            if case_id in fold_by_case:
                raise ValueError(f"Case appears in more than one source fold: {case_id}")
            fold_by_case[case_id] = fold_number
    if set(fold_by_case) != set(case_ids):
        raise ValueError("Saved OOF cases do not match the frozen fold manifest")
    expected_folds = np.asarray([fold_by_case[case_id] for case_id in case_ids], dtype=int)
    if not np.array_equal(folds, expected_folds):
        raise ValueError("Saved OOF fold assignments differ from the frozen fold manifest")

    if not np.array_equal(truth[:, COP_INDEX], truth[:, QCOOL_INDEX] / truth[:, WTOTAL_INDEX]):
        raise ValueError("The saved COP targets do not satisfy the archived Qcool / total-work identity")
    if np.any(predictions[..., WTOTAL_INDEX] <= 0):
        raise ValueError("Predicted total work must stay positive before ratio postprocessing")
    for policy_index, policy in enumerate(POLICIES):
        expected_rmse = np.asarray(
            source_summary["metrics"]["all_valid_oof"][f"{policy}/mlp_ensemble"]["rmse"]["COP"]["values_by_seed"],
            dtype=float,
        )
        direct_error = predictions[policy_index, :, :, COP_INDEX] - truth[None, :, COP_INDEX]
        reconstructed_rmse = np.sqrt(np.mean(direct_error**2, axis=1))
        if not np.array_equal(expected_rmse, reconstructed_rmse):
            raise ValueError(f"Direct COP RMSE does not replay the source summary for {policy}")
    return data, protocol, source_summary, case_ids, groups, folds, truth, predictions


def _metric_summary(values_by_seed: list[float]) -> dict[str, Any]:
    values = np.asarray(values_by_seed, dtype=float)
    return {
        "mean": float(values.mean()),
        "sample_sd_across_seeds": float(values.std(ddof=1)),
        "values_by_seed": values.tolist(),
    }


def _build() -> tuple[dict[str, Any], dict[str, Any], bytes]:
    source_hashes = _source_hashes()
    _, source_protocol, source_summary, case_ids, groups, folds, truth, predictions = _load()
    rows: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    for policy_index, policy in enumerate(POLICIES):
        result[policy] = {}
        for group_id, group_label in GROUPS.items():
            mask = np.ones(len(groups), dtype=bool) if group_id == 0 else groups == group_id
            if not np.any(mask):
                raise ValueError(f"No scored cases for {group_label}")
            direct_values: list[float] = []
            ratio_values: list[float] = []
            seedwise_worse = 0
            seedwise_equal = 0
            max_prediction_difference = 0.0
            for seed_index in range(predictions.shape[1]):
                predicted = predictions[policy_index, seed_index, mask]
                target = truth[mask, COP_INDEX]
                direct = predicted[:, COP_INDEX]
                qcool = predicted[:, QCOOL_INDEX]
                total_work = predicted[:, WTOTAL_INDEX]
                ratio = qcool / total_work
                direct_rmse = float(np.sqrt(np.mean((direct - target) ** 2)))
                ratio_rmse = float(np.sqrt(np.mean((ratio - target) ** 2)))
                direct_values.append(direct_rmse)
                ratio_values.append(ratio_rmse)
                if ratio_rmse > direct_rmse:
                    seedwise_worse += 1
                elif ratio_rmse == direct_rmse:
                    seedwise_equal += 1
                max_prediction_difference = max(max_prediction_difference, float(np.max(np.abs(direct - ratio))))
            direct_summary = _metric_summary(direct_values)
            ratio_summary = _metric_summary(ratio_values)
            result[policy][group_label] = {
                "case_count": int(mask.sum()),
                "direct_cop_rmse": direct_summary,
                "qcool_divided_by_predicted_total_work_rmse": ratio_summary,
                "ratio_postprocessing_worse_seeds": seedwise_worse,
                "ratio_postprocessing_equal_seeds": seedwise_equal,
                "ratio_postprocessing_better_seeds": predictions.shape[1] - seedwise_worse - seedwise_equal,
                "max_abs_difference_between_direct_and_ratio_predictions": max_prediction_difference,
            }

        for seed_index in range(predictions.shape[1]):
            for case_index, case_id in enumerate(case_ids):
                predicted = predictions[policy_index, seed_index, case_index]
                direct_error = float(predicted[COP_INDEX] - truth[case_index, COP_INDEX])
                ratio_prediction = float(predicted[QCOOL_INDEX] / predicted[WTOTAL_INDEX])
                ratio_error = float(ratio_prediction - truth[case_index, COP_INDEX])
                rows.append({
                    "case_id": case_id,
                    "parameter_group": GROUPS[int(groups[case_index])],
                    "fold": int(folds[case_index]),
                    "training_policy": policy,
                    "seed_index": seed_index,
                    "true_COP": float(truth[case_index, COP_INDEX]),
                    "direct_COP_prediction": float(predicted[COP_INDEX]),
                    "ratio_COP_prediction": ratio_prediction,
                    "predicted_Qcool_J": float(predicted[QCOOL_INDEX]),
                    "predicted_Wtotal_for_COP_J": float(predicted[WTOTAL_INDEX]),
                    "direct_COP_squared_error": direct_error**2,
                    "ratio_COP_squared_error": ratio_error**2,
                    "ratio_minus_direct_squared_error": ratio_error**2 - direct_error**2,
                })

    expected_rows = len(case_ids) * predictions.shape[1] * len(POLICIES)
    row_keys = [(row["case_id"], row["training_policy"], row["seed_index"]) for row in rows]
    if len(rows) != expected_rows or len(set(row_keys)) != expected_rows:
        raise ValueError("Per-case CSV must contain one unique row per case, policy and seed")

    csv_payload = _csv_bytes(rows)
    protocol = {
        "status": "prepared_wp2_cop_ratio_postprocessing_audit",
        "purpose": "Evaluate replacing the saved direct COP output with predicted cooling capacity divided by predicted total work, using existing train-role OOF outputs only.",
        "source_hashes": source_hashes,
        "supersedes_first_export": {
            "directory": "evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r1",
            "reason": "The first CSV export collected rows during both subgroup aggregation and overall serialization, producing 522 repeated records instead of 174 unique case-policy-seed records. Its summary metrics are unaffected; the first bundle is preserved as an audit trail.",
            "first_summary_sha256": sha256_file(FIRST_OUTPUT / "summary.json"),
            "first_csv_sha256": sha256_file(FIRST_OUTPUT / "per_case_predictions.csv"),
        },
        "scope": {
            "source_run": "wp2_parameter_stratified_scalar_cv_20261201_r1",
            "scored_role": "original training role, valid-physics OOF cases only",
            "case_count": len(case_ids),
            "case_counts_by_parameter_group": {"Parameter 1": int(np.sum(groups == 1)), "Parameter 2": int(np.sum(groups == 2))},
            "fold_count": len(source_protocol["folding"]["folds"]),
            "policies": list(POLICIES),
            "seeds": [701, 702, 703],
            "prediction_methods": [
                "direct: stored MLP COP output",
                "ratio postprocessing: stored MLP Qcool output divided by stored MLP Wtotal_for_COP output",
            ],
            "historical_calibration_or_test_rows_used": False,
            "fresh_training_calls": 0,
            "fresh_physical_solver_calls": 0,
        },
        "per_case_csv": {
            "row_count": len(rows),
            "unique_case_policy_seed_key_count": len(set(row_keys)),
        },
        "identity": {
            "truth_relation": "COP = Qcool / Wtotal_for_COP",
            "max_abs_truth_residual": float(np.max(np.abs(truth[:, COP_INDEX] - truth[:, QCOOL_INDEX] / truth[:, WTOTAL_INDEX]))),
            "minimum_predicted_total_work_by_policy_and_seed": predictions[..., WTOTAL_INDEX].min(axis=2).tolist(),
            "nonpositive_predicted_total_work_count": int(np.sum(predictions[..., WTOTAL_INDEX] <= 0)),
        },
        "metric": "Per-seed RMSE over the indicated OOF cases; mean and sample standard deviation summarize the three model seeds and are not confidence intervals.",
        "csv_sha256": hashlib.sha256(csv_payload).hexdigest(),
    }
    summary = {
        "status": "completed_wp2_cop_ratio_postprocessing_audit",
        "interpretation": "The ratio substitution enforces the algebraic identity on predictions but is less accurate than the direct COP output on the pooled 29-case OOF cohort for each of the three seeds under both training policies. This is a postprocessing diagnostic, not a trained constrained model.",
        "results": result,
        "limits": [
            "Only 29 valid cases from the original training role are scored; historical calibration and test cases are excluded.",
            "Parameter 2 contains four cases and its subgroup seed results are exploratory.",
            "The reference and ratio values use the same saved predictions, so no new fitting or solver run is performed.",
            "Seed spread is not a confidence interval across designs.",
            "This comparison does not test an identity penalty during training, a constrained multi-output model, or new-design performance.",
        ],
        "csv_sha256": hashlib.sha256(csv_payload).hexdigest(),
    }
    return protocol, summary, csv_payload


def verify(output: Path) -> dict[str, Any]:
    output = output.resolve()
    protocol, summary, csv_payload = _build()
    files = {
        "protocol.json": _json_bytes(protocol),
        "summary.json": _json_bytes(summary),
        "per_case_predictions.csv": csv_payload,
    }
    for name, expected in files.items():
        path = output / name
        if not path.is_file():
            raise FileNotFoundError(f"Required COP audit artifact is missing: {path}")
        if path.read_bytes() != expected:
            raise ValueError(f"COP audit artifact differs from deterministic reconstruction: {name}")
    return {
        "status": "verified_wp2_cop_ratio_postprocessing_audit",
        "protocol_sha256": sha256_file(output / "protocol.json"),
        "summary_sha256": sha256_file(output / "summary.json"),
        "per_case_csv_sha256": sha256_file(output / "per_case_predictions.csv"),
        "source_hashes_verified": True,
        "29_oof_cases_and_fold_assignments_verified": True,
        "truth_cop_identity_exact": True,
        "all_predicted_total_work_positive": True,
        "source_direct_cop_metrics_replayed": True,
        "historical_calibration_or_test_rows_used": False,
        "fresh_training_calls": 0,
        "fresh_physical_solver_calls": 0,
    }


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    evidence_root = (ROOT / "evidence/local_studies").resolve()
    if not output.is_relative_to(evidence_root) or output == evidence_root:
        raise ValueError("Output must be below evidence/local_studies")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing study: {output}")
    protocol, summary, csv_payload = _build()
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_bytes(_json_bytes(protocol))
    (output / "per_case_predictions.csv").write_bytes(csv_payload)
    (output / "summary.json").write_bytes(_json_bytes(summary))
    result = verify(output)
    (output / "verification.json").write_bytes(_json_bytes(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="Create a new evidence directory; existing paths are refused.")
    group.add_argument("--verify", type=Path, help="Recompute and verify an existing audit bundle.")
    args = parser.parse_args()
    result = run(args.output if args.output.is_absolute() else ROOT / args.output) if args.output else verify(
        args.verify if args.verify.is_absolute() else ROOT / args.verify
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

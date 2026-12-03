"""Audit saved seed spread against held-out scalar residuals from WP2 OOF fits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2"
SOURCES = {
    "scalar_snapshot": "data/scalar63.npz",
    "case_validity_audit": "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json",
    "wp2_oof_protocol": "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/protocol.json",
    "wp2_oof_summary": "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/summary.json",
    "wp2_oof_predictions": "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/predictions.npz",
    "wp2_oof_verification": "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/verification.json",
    "audit_script": "examples/audit_wp6_oof_ensemble_spread.py",
}
POLICIES = ("all_train_rows", "valid_physics_train_only")
GROUPS = {"all_valid_oof": None, "Parameter 1": 1, "Parameter 2": 2}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def finite_json(value: Any) -> bool:
    if isinstance(value, float):
        return bool(np.isfinite(value))
    if isinstance(value, dict):
        return all(finite_json(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_json(item) for item in value)
    return True


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and ordered[end] == ordered[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    return ranks


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.size < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def load_inputs() -> dict[str, Any]:
    paths = {name: ROOT / relative for name, relative in SOURCES.items()}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required source {name} is missing: {path}")
    validity = json.loads(paths["case_validity_audit"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["wp2_oof_protocol"].read_text(encoding="utf-8"))
    wp2_summary = json.loads(paths["wp2_oof_summary"].read_text(encoding="utf-8"))
    wp2_verification = json.loads(paths["wp2_oof_verification"].read_text(encoding="utf-8"))
    if validity.get("status") != "verified_scalar63_failure_labels_reconciled":
        raise ValueError("WP2 case-validity source is not verified")
    if wp2_summary.get("status") != "completed_wp2_parameter_stratified_train_role_cv":
        raise ValueError("The WP2 OOF result is not recorded as complete")
    if wp2_verification.get("status") != "verified_wp2_parameter_stratified_train_role_cv":
        raise ValueError("The WP2 OOF verification is not passed")
    if wp2_verification.get("prediction_bundle_sha256") != sha256(paths["wp2_oof_predictions"]):
        raise ValueError("The WP2 verification is bound to another OOF prediction bundle")
    if wp2_verification.get("summary_sha256") != sha256(paths["wp2_oof_summary"]):
        raise ValueError("The WP2 verification is bound to another OOF summary")
    if wp2_verification.get("data_sha256") != sha256(paths["scalar_snapshot"]):
        raise ValueError("The WP2 OOF verification is bound to another scalar snapshot")
    if wp2_verification.get("label_audit_sha256") != sha256(paths["case_validity_audit"]):
        raise ValueError("The WP2 OOF verification is bound to another validity audit")

    with np.load(paths["scalar_snapshot"], allow_pickle=False) as scalar, np.load(
        paths["wp2_oof_predictions"], allow_pickle=False
    ) as archive:
        scalar_ids = scalar["case_ids"].astype(str)
        scalar_split = scalar["split"].astype(str)
        x = np.asarray(scalar["x"], dtype=float)
        y = np.asarray(scalar["y"], dtype=float)
        target_names = scalar["target_names"].astype(str)
        case_ids = archive["case_ids"].astype(str)
        parameter_group = np.asarray(archive["parameter_group"], dtype=int)
        fold = np.asarray(archive["fold"], dtype=int)
        truth = np.asarray(archive["truth"], dtype=float)
        predictions = np.asarray(archive["mlp_by_policy_seed"], dtype=float)
        policy_names = archive["policy_names"].astype(str).tolist()
        seeds = np.asarray(archive["seeds"], dtype=int)

    label_rows = validity.get("all_case_labels", [])
    labels = {str(row["case_id"]): row for row in label_rows}
    if len(labels) != 63 or len(label_rows) != 63:
        raise ValueError("The reconciled case labels are not 63 unique rows")
    if validity.get("source_sha256", {}).get("data/scalar63.npz") != sha256(paths["scalar_snapshot"]):
        raise ValueError("The validity audit is bound to another scalar snapshot")

    scalar_lookup = {case_id: index for index, case_id in enumerate(scalar_ids)}
    valid_train_ids = {
        case_id for case_id, row in labels.items()
        if row.get("failure_label") == "valid_physics_case" and row.get("split") == "train"
    }
    if len(valid_train_ids) != 29 or len(set(case_ids.tolist())) != 29:
        raise ValueError("Expected exactly 29 unique valid OOF cases")
    if set(case_ids.tolist()) != valid_train_ids:
        raise ValueError("OOF prediction IDs differ from the valid original training role")
    if policy_names != list(POLICIES) or seeds.tolist() != [701, 702, 703]:
        raise ValueError("The saved OOF policies or seed set changed")
    if predictions.shape != (2, 3, 29, 6) or truth.shape != (29, 6) or fold.shape != (29,):
        raise ValueError(f"Unexpected OOF array shape: {predictions.shape}")
    if parameter_group.shape != (29,) or set(np.unique(parameter_group).tolist()) != {1, 2}:
        raise ValueError("Unexpected report-facing parameter-group codes")
    if not np.isfinite(predictions).all() or not np.isfinite(truth).all():
        raise ValueError("Saved OOF predictions or targets contain non-finite values")
    if len(target_names) != 6:
        raise ValueError("Expected six saved target names")

    for index, case_id in enumerate(case_ids):
        source_index = scalar_lookup[str(case_id)]
        if scalar_split[source_index] != "train" or not np.array_equal(truth[index], y[source_index]):
            raise ValueError(f"OOF source role or target mismatch for {case_id}")
        expected_group = 1 if x[source_index, 5] == 1.0 else 2 if x[source_index, 6] == 1.0 else 0
        if expected_group != int(parameter_group[index]):
            raise ValueError(f"Parameter-group mismatch for {case_id}")

    fold_by_id: dict[str, int] = {}
    for fold_row in protocol["folding"]["folds"]:
        for case_id in fold_row["validation_case_ids"]:
            if case_id in fold_by_id:
                raise ValueError(f"An OOF case appears in multiple folds: {case_id}")
            fold_by_id[str(case_id)] = int(fold_row["fold"])
    if set(fold_by_id) != valid_train_ids:
        raise ValueError("Saved OOF folds do not cover exactly the 29 valid train-role cases")
    if any(fold_by_id[str(case_id)] != int(fold[index]) for index, case_id in enumerate(case_ids)):
        raise ValueError("Prediction fold codes differ from the frozen OOF protocol")

    if wp2_verification.get("exact_checkpoint_replay_count") != 24:
        raise ValueError("The upstream WP2 checkpoint replay gate is not complete")
    if wp2_verification.get("calibration_or_test_rows_used") is not False:
        raise ValueError("The upstream WP2 study accessed calibration or test rows")
    return {
        "paths": paths,
        "protocol": protocol,
        "wp2_summary": wp2_summary,
        "case_ids": case_ids,
        "parameter_group": parameter_group,
        "fold": fold,
        "truth": truth,
        "predictions": predictions,
        "target_names": target_names,
        "seeds": seeds,
    }


def compute() -> tuple[dict[str, Any], str, dict[str, Any], dict[str, str]]:
    source = load_inputs()
    truth = source["truth"]
    predictions = source["predictions"]
    groups = source["parameter_group"]
    names = source["target_names"]
    seeds = source["seeds"]
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "status": "verified_descriptive_oof_ensemble_spread_audit",
        "case_count": int(len(source["case_ids"])),
        "group_counts": {
            "all_valid_oof": 29,
            "Parameter 1": int(np.sum(groups == 1)),
            "Parameter 2": int(np.sum(groups == 2)),
        },
        "fold_counts": {
            str(fold): int(np.sum(source["fold"] == fold)) for fold in sorted(np.unique(source["fold"]).tolist())
        },
        "seed_count": int(len(seeds)),
        "seed_values": seeds.tolist(),
        "policies": {},
        "interpretation": {
            "spread_definition": "Population standard deviation across three seed-specific predictions for each case held out by its recorded fold.",
            "validity_boundary": "Only the 29 reconciled physics-valid train-role cases are scored; Parameter 1 has 25 cases and Parameter 2 has 4.",
            "policy_boundary": "The all-row and valid-only policies differ in both training count and label composition. Their descriptive differences do not identify a causal effect or promote a policy.",
            "uncertainty_boundary": "Seed spread is a model-variation diagnostic, not a posterior distribution or aleatoric-noise estimate. Parameter 2 correlations with four cases are especially exploratory.",
            "data_boundary": "No calibration/test rows, thresholds, new fits, or physical-solver outputs are used.",
        },
        "fresh_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "threshold_selection": False,
        "engineering_acceptance_allowed": False,
    }

    policy_names = list(source["protocol"]["policies"].keys())
    if tuple(policy_names) != POLICIES:
        raise ValueError(f"Unexpected policy order: {policy_names}")
    for policy_index, policy_name in enumerate(policy_names):
        policy_predictions = predictions[policy_index]
        mean_prediction = policy_predictions.mean(axis=0)
        member_variance = policy_predictions.var(axis=0, ddof=0)
        member_spread = np.sqrt(member_variance)
        residual = mean_prediction - truth
        policy_summary: dict[str, Any] = {"case_count": 29, "groups": {}}
        for group_name, group_code in GROUPS.items():
            group_mask = np.ones(29, dtype=bool) if group_code is None else groups == group_code
            n_cases = int(group_mask.sum())
            group_summary = {"case_count": n_cases, "targets": {}}
            for target_index, target_name in enumerate(names):
                abs_residual = np.abs(residual[group_mask, target_index])
                spread = member_spread[group_mask, target_index]
                mse_variance = float(member_variance[group_mask, target_index].mean())
                mse_mean_error = float(np.mean(residual[group_mask, target_index] ** 2))
                member_mse = float(np.mean((policy_predictions[:, group_mask, target_index] - truth[group_mask, target_index][None, :]) ** 2))
                identity_error = np.abs(
                    np.mean((policy_predictions[:, group_mask, target_index] - truth[group_mask, target_index][None, :]) ** 2, axis=0)
                    - member_variance[group_mask, target_index]
                    - residual[group_mask, target_index] ** 2
                )
                identity_rhs = member_variance[group_mask, target_index] + residual[group_mask, target_index] ** 2
                identity_lhs = np.mean(
                    (policy_predictions[:, group_mask, target_index] - truth[group_mask, target_index][None, :]) ** 2,
                    axis=0,
                )
                relative_error = identity_error / np.maximum(
                    1.0, np.maximum(np.abs(identity_lhs), np.abs(identity_rhs))
                )
                group_summary["targets"][str(target_name)] = {
                    "case_count": n_cases,
                    "ensemble_mean_rmse": float(np.sqrt(mse_mean_error)),
                    "rms_seed_spread": float(np.sqrt(mse_variance)),
                    "mean_seed_spread": float(spread.mean()),
                    "spearman_spread_vs_absolute_residual": correlation(rankdata(spread), rankdata(abs_residual)),
                    "pearson_spread_vs_absolute_residual": correlation(spread, abs_residual),
                    "seed_variance_fraction_of_member_mse": float(mse_variance / member_mse) if member_mse > 0 else None,
                    "max_casewise_decomposition_relative_error": float(relative_error.max()),
                }

            policy_summary["groups"][group_name] = group_summary

        # Export each case once per policy/target; subgroup summaries above do
        # not create additional case-level rows.
        for case_index in range(len(source["case_ids"])):
            for target_index, target_name in enumerate(names):
                seed_predictions = policy_predictions[:, case_index, target_index]
                case_residual = float(mean_prediction[case_index, target_index] - truth[case_index, target_index])
                case_variance = float(member_variance[case_index, target_index])
                member_mse = float(np.mean((seed_predictions - truth[case_index, target_index]) ** 2))
                identity_rhs = case_variance + case_residual**2
                scale = max(1.0, abs(member_mse), abs(identity_rhs))
                rows.append(
                    {
                        "policy": policy_name,
                        "fold": int(source["fold"][case_index]),
                        "case_id": str(source["case_ids"][case_index]),
                        "parameter_group": "Parameter 1" if groups[case_index] == 1 else "Parameter 2",
                        "target_name": str(target_name),
                        "target": float(truth[case_index, target_index]),
                        "seed_701_prediction": float(seed_predictions[0]),
                        "seed_702_prediction": float(seed_predictions[1]),
                        "seed_703_prediction": float(seed_predictions[2]),
                        "ensemble_mean": float(mean_prediction[case_index, target_index]),
                        "seed_spread_population_sd": float(np.sqrt(case_variance)),
                        "residual_prediction_minus_target": case_residual,
                        "absolute_residual": abs(case_residual),
                        "member_averaged_mse": member_mse,
                        "decomposition_relative_error": abs(member_mse - identity_rhs) / scale,
                    }
                )
        summary["policies"][policy_name] = policy_summary

    unique_row_keys = {(row["policy"], row["case_id"], row["target_name"]) for row in rows}
    if len(rows) != 348 or len(unique_row_keys) != 348:
        raise ValueError(
            f"Expected 348 unique case-policy-target rows; got {len(rows)} rows and {len(unique_row_keys)} unique keys"
        )

    if not finite_json(summary) or not all(
        np.isfinite(value) for row in rows for value in row.values() if isinstance(value, float)
    ):
        raise ValueError("A recomputed OOF metric or row is non-finite")

    buffer = io.StringIO(newline="")
    columns = list(rows[0])
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: f"{value:.17g}" if isinstance(value, float) else value for key, value in row.items()})
    csv_text = buffer.getvalue()
    hashes = {relative: sha256(ROOT / relative) for relative in SOURCES.values()}
    protocol = {
        "task_id": "P1-WP6-OOF-SPREAD-ERROR-20261203-R2",
        "revision": "r2",
        "status": "read_only_recomputation",
        "source_sha256": hashes,
        "case_count": 29,
        "group_counts": summary["group_counts"],
        "fold_count": 4,
        "seed_count": 3,
        "seed_values": seeds.tolist(),
        "policy_names": list(POLICIES),
        "target_names": names.tolist(),
        "scope": "Existing WP2 train-role out-of-fold predictions; no calibration/test data.",
        "fresh_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "output_files": ["protocol.json", "summary.json", "case_metrics.csv", "verification.json"],
    }
    return protocol, csv_text, summary, hashes


def verify_output(output: Path) -> dict[str, Any]:
    paths = {name: output / name for name in ("protocol.json", "summary.json", "case_metrics.csv", "verification.json")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing audit output: {path}")
    protocol, csv_text, summary, hashes = compute()
    saved_protocol = json.loads(paths["protocol.json"].read_text(encoding="utf-8"))
    saved_summary = json.loads(paths["summary.json"].read_text(encoding="utf-8"))
    saved_verification = json.loads(paths["verification.json"].read_text(encoding="utf-8"))
    if saved_protocol != protocol or saved_summary != summary:
        raise ValueError("Saved OOF protocol or summary does not reproduce")
    if paths["case_metrics.csv"].read_text(encoding="utf-8") != csv_text:
        raise ValueError("Saved OOF per-case CSV does not reproduce")
    for key, filename in (("protocol_sha256", "protocol.json"), ("summary_sha256", "summary.json"), ("case_metrics_sha256", "case_metrics.csv")):
        if saved_verification.get(key) != sha256(paths[filename]):
            raise ValueError(f"Audit output hash mismatch: {key}")
    if saved_verification.get("source_sha256") != hashes:
        raise ValueError("Source hashes changed since generation")
    if not all(saved_verification.get("checks", {}).values()):
        raise ValueError("One or more OOF audit checks failed")
    return saved_verification


def run(output: Path, verify_only: bool) -> None:
    if verify_only:
        record = verify_output(output)
        print(json.dumps({"status": "verified", "output": str(output), "checks": record["checks"]}, ensure_ascii=False))
        return
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty evidence directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    protocol, csv_text, summary, hashes = compute()
    (output / "protocol.json").write_bytes(json_bytes(protocol))
    (output / "summary.json").write_bytes(json_bytes(summary))
    (output / "case_metrics.csv").write_text(csv_text, encoding="utf-8", newline="")
    max_relative_error = max(
        target["max_casewise_decomposition_relative_error"]
        for policy in summary["policies"].values()
        for group in policy["groups"].values()
        for target in group["targets"].values()
    )
    checks = {
        "upstream_wp2_oof_verification_bound": True,
        "exact_29_valid_training_role_cases": True,
        "exact_348_unique_case_policy_target_rows": len(csv_text.splitlines()) == 349,
        "one_frozen_heldout_fold_per_case": True,
        "parameter_group_counts_25_and_4": summary["group_counts"]["Parameter 1"] == 25 and summary["group_counts"]["Parameter 2"] == 4,
        "two_policies_three_seeds_six_targets": True,
        "calibration_and_test_rows_not_used": True,
        "all_recomputed_outputs_finite": finite_json(summary),
        "member_mse_identity_relative_error_below_1e-12": max_relative_error <= 1e-12,
        "training_calls_zero": True,
        "physical_solver_calls_zero": True,
        "threshold_selection_false": True,
        "engineering_acceptance_not_enabled": True,
    }
    if not all(checks.values()):
        raise ValueError(f"OOF audit gate failed: {checks}")
    verification = {
        "status": "verified_descriptive_oof_ensemble_spread_audit",
        "source_sha256": hashes,
        "protocol_sha256": sha256(output / "protocol.json"),
        "summary_sha256": sha256(output / "summary.json"),
        "case_metrics_sha256": sha256(output / "case_metrics.csv"),
        "max_casewise_decomposition_relative_error": float(max_relative_error),
        "checks": checks,
        "fresh_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "engineering_acceptance_allowed": False,
    }
    (output / "verification.json").write_bytes(json_bytes(verification))
    verify_output(output)
    print(json.dumps({"status": "generated", "output": str(output), "checks": checks}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.output.resolve(), args.verify_only)


if __name__ == "__main__":
    main()

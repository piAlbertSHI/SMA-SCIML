"""Audit saved scalar-ensemble spread against residuals on physics-valid cases.

The audit reads archived predictions and labels only. It does not fit a model,
choose a threshold, call a physical solver, or identify aleatoric noise.
"""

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
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp6_aleatoric_decomposition_20261203_r2"
SOURCES = {
    "scalar_snapshot": "data/scalar63.npz",
    "uq_predictions": "data/uq_predictions.npz",
    "case_validity_audit": "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json",
    "wp6_readiness_audit": "evidence/local_studies/wp6_evidence_readiness_20261203_r6/audit.json",
    "audit_script": "examples/audit_wp6_aleatoric_decomposition.py",
}
EXPECTED_RAW_SPLIT_COUNTS = {"train": 37, "calibration": 13, "test": 13}
EXPECTED_VALID_SPLIT_COUNTS = {"train": 29, "calibration": 13, "test": 12}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def has_only_finite_numbers(value: Any) -> bool:
    if isinstance(value, float):
        return bool(np.isfinite(value))
    if isinstance(value, dict):
        return all(has_only_finite_numbers(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(has_only_finite_numbers(item) for item in value)
    return True


def rankdata(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks, including deterministic tie handling."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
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


def _load_inputs() -> dict[str, Any]:
    paths = {name: ROOT / relative for name, relative in SOURCES.items()}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required source {name} is missing: {path}")

    validity = json.loads(paths["case_validity_audit"].read_text(encoding="utf-8"))
    readiness = json.loads(paths["wp6_readiness_audit"].read_text(encoding="utf-8"))
    if validity.get("status") != "verified_scalar63_failure_labels_reconciled":
        raise ValueError("The WP2 case-validity reconciliation is not verified")
    if validity.get("source_sha256", {}).get("data/scalar63.npz") != sha256(paths["scalar_snapshot"]):
        raise ValueError("The case-validity audit is bound to a different scalar snapshot")
    if readiness.get("status") != "verified_wp6_evidence_readiness_open_boundary":
        raise ValueError("The existing WP6 readiness boundary is not verified")
    if readiness.get("scalar_uq", {}).get("member_count") != 5:
        raise ValueError("The WP6 readiness record does not describe a five-member ensemble")

    labels = validity.get("all_case_labels", [])
    label_by_id = {str(row["case_id"]): row for row in labels}
    if len(labels) != 63 or len(label_by_id) != 63:
        raise ValueError("The reconciled label table must contain 63 unique cases")
    valid_ids = {
        case_id
        for case_id, row in label_by_id.items()
        if row.get("failure_label") == "valid_physics_case"
    }
    invalid_ids = {
        case_id
        for case_id, row in label_by_id.items()
        if row.get("failure_label") != "valid_physics_case"
    }
    if len(valid_ids) != 54 or len(invalid_ids) != 9 or valid_ids & invalid_ids:
        raise ValueError("The reconciled physics-valid/invalid case counts changed")

    with np.load(paths["scalar_snapshot"], allow_pickle=False) as scalar, np.load(
        paths["uq_predictions"], allow_pickle=False
    ) as uq:
        case_ids = scalar["case_ids"].astype(str)
        uq_case_ids = uq["case_ids"].astype(str)
        split = scalar["split"].astype(str)
        targets = np.asarray(scalar["y"], dtype=float)
        uq_targets = np.asarray(uq["targets"], dtype=float)
        members = np.asarray(uq["member_predictions"], dtype=float)
        target_names = scalar["target_names"].astype(str)

    if case_ids.shape != (63,) or len(set(case_ids.tolist())) != 63:
        raise ValueError("The scalar snapshot must have 63 unique case IDs")
    if not np.array_equal(case_ids, uq_case_ids):
        raise ValueError("The scalar and UQ files have different case order")
    if set(case_ids.tolist()) != set(label_by_id):
        raise ValueError("The scalar IDs do not match the reconciled case-label table")
    if not np.array_equal(targets, uq_targets):
        raise ValueError("The scalar target matrix differs from the UQ target matrix")
    if members.shape != (5, 63, len(target_names)) or targets.shape != (63, len(target_names)):
        raise ValueError(f"Unexpected scalar ensemble shape: {members.shape}")
    if len(target_names) != 6 or not np.isfinite(targets).all() or not np.isfinite(members).all():
        raise ValueError("Targets and all saved member predictions must be finite")

    split_by_id = dict(zip(case_ids.tolist(), split.tolist()))
    for case_id, row in label_by_id.items():
        if row.get("split") != split_by_id[case_id]:
            raise ValueError(f"Split mismatch for reconciled case {case_id}")
    raw_split_counts = {name: int(np.sum(split == name)) for name in EXPECTED_RAW_SPLIT_COUNTS}
    if raw_split_counts != EXPECTED_RAW_SPLIT_COUNTS:
        raise ValueError(f"Raw split counts changed: {raw_split_counts}")

    is_valid = np.asarray([case_id in valid_ids for case_id in case_ids], dtype=bool)
    valid_split_counts = {
        name: int(np.sum(is_valid & (split == name))) for name in EXPECTED_VALID_SPLIT_COUNTS
    }
    if valid_split_counts != EXPECTED_VALID_SPLIT_COUNTS:
        raise ValueError(f"Valid-only split counts changed: {valid_split_counts}")

    return {
        "paths": paths,
        "case_ids": case_ids,
        "split": split,
        "targets": targets,
        "members": members,
        "target_names": target_names,
        "valid_mask": is_valid,
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "raw_split_counts": raw_split_counts,
        "valid_split_counts": valid_split_counts,
    }


def _compute() -> tuple[dict[str, Any], str, dict[str, Any], dict[str, str]]:
    source = _load_inputs()
    case_ids = source["case_ids"]
    split = source["split"]
    targets = source["targets"]
    members = source["members"]
    names = source["target_names"]
    valid_mask = source["valid_mask"]
    member_mean = members.mean(axis=0)
    member_variance = members.var(axis=0, ddof=0)
    member_spread = np.sqrt(member_variance)
    residual = member_mean - targets

    summary: dict[str, Any] = {
        "status": "verified_descriptive_ensemble_spread_residual_audit",
        "scope": "Archived predictions and labels only; valid physics cases only.",
        "case_counts": {
            "raw_total": int(len(case_ids)),
            "valid_total": int(valid_mask.sum()),
            "excluded_invalid_total": int((~valid_mask).sum()),
            "raw_by_split": source["raw_split_counts"],
            "valid_by_split": source["valid_split_counts"],
        },
        "ensemble_member_count": int(members.shape[0]),
        "target_names": names.tolist(),
        "split_results": {},
        "interpretation": {
            "member_variance_identity": "For each case and target, mean squared error across the five saved members equals population variance across members plus squared residual of the ensemble mean, up to floating-point precision.",
            "uncertainty_boundary": "Between-member spread and saved residuals are descriptive. The ensemble is not a posterior sample, and aleatoric measurement noise is not identifiable from one deterministic archived outcome per case.",
            "split_boundary": "Train rows are in-sample diagnostics. Calibration and test rows are recomputed descriptively only; no model, threshold, or acceptance rule is fitted or selected from them.",
            "small_sample_boundary": "Calibration and valid test groups contain 13 and 12 cases. Correlations are descriptive and are not calibration or risk guarantees.",
        },
        "fresh_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "threshold_selection": False,
        "engineering_acceptance_allowed": False,
    }

    rows: list[dict[str, Any]] = []
    for split_name in EXPECTED_VALID_SPLIT_COUNTS:
        case_mask = valid_mask & (split == split_name)
        case_indices = np.flatnonzero(case_mask)
        split_metrics: dict[str, Any] = {"case_count": int(case_indices.size), "targets": {}}
        for target_index, target_name in enumerate(names):
            truth = targets[case_indices, target_index]
            mean_prediction = member_mean[case_indices, target_index]
            variance = member_variance[case_indices, target_index]
            spread = member_spread[case_indices, target_index]
            signed_residual = mean_prediction - truth
            absolute_residual = np.abs(signed_residual)
            member_predictions = members[:, case_indices, target_index]
            member_squared_error = (member_predictions - truth[None, :]) ** 2
            member_average_mse_by_case = member_squared_error.mean(axis=0)
            identity_rhs = variance + signed_residual**2
            identity_error = np.abs(member_average_mse_by_case - identity_rhs)
            identity_relative_error = identity_error / np.maximum(
                1.0,
                np.maximum(np.abs(member_average_mse_by_case), np.abs(identity_rhs)),
            )

            member_mse = float(member_squared_error.mean())
            spread_component = float(variance.mean())
            mean_residual_component = float(np.mean(signed_residual**2))
            split_metrics["targets"][str(target_name)] = {
                "case_count": int(case_indices.size),
                "mean_ensemble_spread_population_sd": float(spread.mean()),
                "rms_ensemble_spread_population_sd": float(np.sqrt(spread_component)),
                "ensemble_mean_bias_prediction_minus_target": float(signed_residual.mean()),
                "ensemble_mean_mae": float(absolute_residual.mean()),
                "ensemble_mean_rmse": float(np.sqrt(mean_residual_component)),
                "between_member_variance_component": spread_component,
                "squared_ensemble_mean_residual_component": mean_residual_component,
                "member_averaged_mse": member_mse,
                "member_variance_fraction_of_member_mse": (
                    float(spread_component / member_mse) if member_mse > 0.0 else None
                ),
                "spread_vs_absolute_residual_pearson_r": correlation(spread, absolute_residual),
                "spread_vs_absolute_residual_spearman_rho": correlation(
                    rankdata(spread), rankdata(absolute_residual)
                ),
                "max_casewise_decomposition_abs_error": float(identity_error.max()),
                "max_casewise_decomposition_relative_error": float(identity_relative_error.max()),
            }

            for local_index, case_index in enumerate(case_indices):
                rows.append(
                    {
                        "split": split_name,
                        "case_id": str(case_ids[case_index]),
                        "target_name": str(target_name),
                        "target": float(truth[local_index]),
                        "ensemble_mean": float(mean_prediction[local_index]),
                        "ensemble_spread_population_sd": float(spread[local_index]),
                        "ensemble_variance_population": float(variance[local_index]),
                        "residual_prediction_minus_target": float(signed_residual[local_index]),
                        "absolute_residual": float(absolute_residual[local_index]),
                        "squared_residual": float(signed_residual[local_index] ** 2),
                        "member_averaged_squared_error": float(member_average_mse_by_case[local_index]),
                        "decomposition_abs_error": float(identity_error[local_index]),
                        "decomposition_relative_error": float(identity_relative_error[local_index]),
                    }
                )
        summary["split_results"][split_name] = split_metrics

    if not has_only_finite_numbers(summary) or not all(
        np.isfinite(value)
        for row in rows
        for value in row.values()
        if isinstance(value, float)
    ):
        raise ValueError("A recomputed summary or per-case output is non-finite")

    csv_buffer = io.StringIO(newline="")
    columns = list(rows[0])
    writer = csv.DictWriter(csv_buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: f"{value:.17g}" if isinstance(value, float) else value for key, value in row.items()})
    csv_text = csv_buffer.getvalue()

    hashes = {relative: sha256(ROOT / relative) for relative in SOURCES.values()}
    protocol = {
        "task_id": "P1-WP6-ALEATORIC-DECOMPOSITION-20261203-R2",
        "revision": "r2",
        "status": "read_only_diagnostic",
        "source_sha256": hashes,
        "raw_split_counts": source["raw_split_counts"],
        "valid_only_split_counts": source["valid_split_counts"],
        "valid_case_count": int(valid_mask.sum()),
        "excluded_invalid_case_count": int((~valid_mask).sum()),
        "member_count": int(members.shape[0]),
        "target_names": names.tolist(),
        "spread_definition": "Population standard deviation across the five saved member predictions, ddof=0.",
        "error_definition": "Residual of the ensemble mean against the archived target; case validity is inherited from the verified WP2 reconciliation.",
        "allowed_operations": ["read archived arrays", "recompute descriptive metrics", "verify algebraic member-MSE identity"],
        "prohibited_operations": ["fit or refit", "select thresholds", "promote a model", "call physical solver", "claim aleatoric-noise identification"],
        "fresh_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "output_files": ["protocol.json", "summary.json", "case_metrics.csv", "verification.json"],
    }
    return protocol, csv_text, summary, hashes


def _verify_output(output: Path) -> dict[str, Any]:
    protocol_path = output / "protocol.json"
    summary_path = output / "summary.json"
    cases_path = output / "case_metrics.csv"
    verification_path = output / "verification.json"
    for path in (protocol_path, summary_path, cases_path, verification_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required audit output is missing: {path}")

    protocol, csv_text, summary, hashes = _compute()
    saved_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    saved_verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if saved_protocol != protocol:
        raise ValueError("Saved protocol differs from current sources or definitions")
    if saved_summary != summary:
        raise ValueError("Saved summary does not reproduce from the archived inputs")
    if cases_path.read_text(encoding="utf-8") != csv_text:
        raise ValueError("Saved per-case CSV does not reproduce from the archived inputs")
    current_outputs = {
        "protocol_sha256": sha256(protocol_path),
        "summary_sha256": sha256(summary_path),
        "case_metrics_sha256": sha256(cases_path),
    }
    for key, expected in current_outputs.items():
        if saved_verification.get(key) != expected:
            raise ValueError(f"Verification output hash mismatch: {key}")
    if saved_verification.get("source_sha256") != hashes:
        raise ValueError("Verification source hashes changed")
    checks = saved_verification.get("checks", {})
    if not all(checks.values()):
        raise ValueError("One or more recorded verification checks are false")
    return saved_verification


def run(output: Path, verify_only: bool) -> None:
    if verify_only:
        verification = _verify_output(output)
        print(json.dumps({"status": "verified", "output": str(output), "checks": verification["checks"]}, ensure_ascii=False))
        return
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty evidence directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    protocol, csv_text, summary, hashes = _compute()
    (output / "protocol.json").write_bytes(json_bytes(protocol))
    (output / "summary.json").write_bytes(json_bytes(summary))
    (output / "case_metrics.csv").write_text(csv_text, encoding="utf-8", newline="")
    max_abs_closure = max(
        target["max_casewise_decomposition_abs_error"]
        for split_result in summary["split_results"].values()
        for target in split_result["targets"].values()
    )
    max_relative_closure = max(
        target["max_casewise_decomposition_relative_error"]
        for split_result in summary["split_results"].values()
        for target in split_result["targets"].values()
    )
    checks = {
        "source_hashes_bound": True,
        "63_unique_case_ids_reconciled": True,
        "54_valid_and_9_invalid_cases_reconciled": True,
        "valid_only_split_counts_29_13_12": True,
        "five_members_and_six_targets_verified": True,
        "all_recomputed_outputs_finite": has_only_finite_numbers(summary),
        "member_mse_identity_relative_error_below_1e-12": bool(max_relative_closure <= 1e-12),
        "training_calls_zero": True,
        "physical_solver_calls_zero": True,
        "aleatoric_noise_identification_not_claimed": True,
        "engineering_acceptance_not_enabled": True,
    }
    if not all(checks.values()):
        raise ValueError(f"Audit verification gate failed: {checks}")
    verification = {
        "status": "verified_descriptive_ensemble_spread_residual_audit",
        "source_sha256": hashes,
        "protocol_sha256": sha256(output / "protocol.json"),
        "summary_sha256": sha256(output / "summary.json"),
        "case_metrics_sha256": sha256(output / "case_metrics.csv"),
        "max_casewise_decomposition_abs_error": float(max_abs_closure),
        "max_casewise_decomposition_relative_error": float(max_relative_closure),
        "checks": checks,
        "fresh_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "aleatoric_noise_identifiable": False,
        "engineering_acceptance_allowed": False,
    }
    (output / "verification.json").write_bytes(json_bytes(verification))
    _verify_output(output)
    print(json.dumps({"status": "generated", "output": str(output), "checks": checks}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.output.resolve(), args.verify_only)


if __name__ == "__main__":
    main()

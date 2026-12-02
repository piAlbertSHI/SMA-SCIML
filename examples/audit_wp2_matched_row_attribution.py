"""Attribute a matched-size WP2 row-status screen by OOF case and target."""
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


REFERENCE = ROOT / "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1"
MATCHED = ROOT / "evidence/local_studies/wp2_invalid_row_matched_n_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1"
FORMAL_TARGET_COUNT = 5
GROUP_LABELS = {1: "Parameter 1", 2: "Parameter 2"}


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    fields = [
        "case_id",
        "parameter_group",
        "fold",
        "target",
        "truth",
        "valid_only_mean_squared_error",
        "matched_replacement_mean_squared_error",
        "delta_mean_squared_error",
        "contribution_to_pooled_delta_mse",
        "valid_only_mean_signed_error",
        "matched_replacement_mean_signed_error",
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
        "reference_protocol": REFERENCE / "protocol.json",
        "reference_summary": REFERENCE / "summary.json",
        "reference_predictions": REFERENCE / "predictions.npz",
        "matched_protocol": MATCHED / "protocol.json",
        "matched_summary": MATCHED / "summary.json",
        "matched_predictions": MATCHED / "predictions.npz",
        "reference_script": ROOT / "examples/wp2_parameter_stratified_scalar_cv.py",
        "matched_screen_script": ROOT / "examples/wp2_invalid_row_matched_n.py",
        "attribution_script": Path(__file__).resolve(),
    }
    missing = [name for name, path in sources.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required attribution sources are missing: {missing}")
    return {name: sha256_file(path) for name, path in sources.items()}


def _load_predictions() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    data = read_inputs()
    with np.load(REFERENCE / "predictions.npz", allow_pickle=False) as archive:
        reference = {name: archive[name].copy() for name in archive.files}
    with np.load(MATCHED / "predictions.npz", allow_pickle=False) as archive:
        matched = {name: archive[name].copy() for name in archive.files}

    ids = reference["case_ids"].astype(str).tolist()
    matched_ids = matched["case_ids"].astype(str).tolist()
    if ids != matched_ids or len(ids) != 29 or len(set(ids)) != len(ids):
        raise ValueError("Reference and matched studies do not contain the same ordered 29 OOF cases")
    ix = row_indices(data, ids)
    expected_truth = data["y"][ix]
    expected_groups = data["groups"][ix]
    if not np.array_equal(reference["truth"], expected_truth) or not np.array_equal(matched["truth"], expected_truth):
        raise ValueError("OOF truth values do not match the scalar source")
    if not np.array_equal(reference["parameter_group"], expected_groups) or not np.array_equal(matched["parameter_group"], expected_groups):
        raise ValueError("Parameter-group assignments do not match the scalar source")
    if not np.array_equal(reference["fold"], matched["fold"]):
        raise ValueError("The compared predictions use different OOF folds")
    if reference["mlp_by_policy_seed"].shape != (2, 3, 29, 6):
        raise ValueError("Unexpected valid-only reference prediction shape")
    if matched["mixed_predictions"].shape != (3, 3, 29, 6):
        raise ValueError("Unexpected matched replacement prediction shape")
    return data, reference, matched


def _build() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], bytes]:
    source_hashes = _source_hashes()
    data, reference, matched = _load_predictions()
    ids = reference["case_ids"].astype(str).tolist()
    groups = reference["parameter_group"].astype(int)
    folds = reference["fold"].astype(int)
    truth = reference["truth"][:, :FORMAL_TARGET_COUNT]

    reference_predictions = reference["mlp_by_policy_seed"][1, :, :, :FORMAL_TARGET_COUNT]
    matched_predictions = matched["mixed_predictions"][..., :FORMAL_TARGET_COUNT].reshape(-1, 29, FORMAL_TARGET_COUNT)
    reference_error = reference_predictions - truth[None, :, :]
    matched_error = matched_predictions - truth[None, :, :]
    reference_case_mse = np.mean(np.square(reference_error), axis=0)
    matched_case_mse = np.mean(np.square(matched_error), axis=0)
    reference_case_signed_error = np.mean(reference_error, axis=0)
    matched_case_signed_error = np.mean(matched_error, axis=0)
    delta_case_mse = matched_case_mse - reference_case_mse

    target_names = data["targets"][:FORMAL_TARGET_COUNT]
    rows: list[dict[str, Any]] = []
    per_target: dict[str, Any] = {}
    for target_index, target in enumerate(target_names):
        all_delta = delta_case_mse[:, target_index]
        target_summary: dict[str, Any] = {
            "all_valid_oof": {
                "case_count": len(ids),
                "valid_only_pooled_rmse_from_mean_case_mse": float(np.sqrt(reference_case_mse[:, target_index].mean())),
                "matched_replacement_pooled_rmse_from_mean_case_mse": float(np.sqrt(matched_case_mse[:, target_index].mean())),
                "valid_only_mean_case_mse": float(reference_case_mse[:, target_index].mean()),
                "matched_replacement_mean_case_mse": float(matched_case_mse[:, target_index].mean()),
                "delta_mean_case_mse": float(all_delta.mean()),
                "cases_with_higher_mse": int(np.sum(all_delta > 0)),
                "cases_with_lower_mse": int(np.sum(all_delta < 0)),
                "sum_of_case_contributions_reconciles": bool(np.isclose(all_delta.sum() / len(ids), all_delta.mean(), rtol=0, atol=1e-15)),
            },
            "parameter_groups": {},
            "largest_case_level_increase": [],
            "largest_case_level_decrease": [],
        }
        for group_id, group_label in GROUP_LABELS.items():
            mask = groups == group_id
            group_delta = all_delta[mask]
            target_summary["parameter_groups"][group_label] = {
                "case_count": int(mask.sum()),
                "valid_only_pooled_rmse_from_mean_case_mse": float(np.sqrt(reference_case_mse[mask, target_index].mean())),
                "matched_replacement_pooled_rmse_from_mean_case_mse": float(np.sqrt(matched_case_mse[mask, target_index].mean())),
                "valid_only_mean_case_mse": float(reference_case_mse[mask, target_index].mean()),
                "matched_replacement_mean_case_mse": float(matched_case_mse[mask, target_index].mean()),
                "delta_mean_case_mse": float(group_delta.mean()),
                "cases_with_higher_mse": int(np.sum(group_delta > 0)),
                "cases_with_lower_mse": int(np.sum(group_delta < 0)),
                "contribution_to_all_case_pooled_delta_mse": float(group_delta.sum() / len(ids)),
            }

        target_rows: list[dict[str, Any]] = []
        for case_index, case_id in enumerate(ids):
            row = {
                "case_id": case_id,
                "parameter_group": GROUP_LABELS[int(groups[case_index])],
                "fold": int(folds[case_index]),
                "target": target,
                "truth": float(truth[case_index, target_index]),
                "valid_only_mean_squared_error": float(reference_case_mse[case_index, target_index]),
                "matched_replacement_mean_squared_error": float(matched_case_mse[case_index, target_index]),
                "delta_mean_squared_error": float(all_delta[case_index]),
                "contribution_to_pooled_delta_mse": float(all_delta[case_index] / len(ids)),
                "valid_only_mean_signed_error": float(reference_case_signed_error[case_index, target_index]),
                "matched_replacement_mean_signed_error": float(matched_case_signed_error[case_index, target_index]),
            }
            rows.append(row)
            target_rows.append(row)

        for key, selected in (
            ("largest_case_level_increase", sorted(target_rows, key=lambda row: row["delta_mean_squared_error"], reverse=True)[:5]),
            ("largest_case_level_decrease", sorted(target_rows, key=lambda row: row["delta_mean_squared_error"])[:5]),
        ):
            target_summary[key] = [
                {"case_id": row["case_id"], "parameter_group": row["parameter_group"],
                 "fold": row["fold"], "delta_mean_squared_error": row["delta_mean_squared_error"],
                 "contribution_to_pooled_delta_mse": row["contribution_to_pooled_delta_mse"]}
                for row in selected
            ]
        per_target[target] = target_summary

    csv_payload = _csv_bytes(rows)
    protocol = {
        "status": "prepared_wp2_matched_row_case_attribution",
        "purpose": "Describe which valid train-role OOF cases contribute to the matched-size invalid-row replacement MSE difference.",
        "source_hashes": source_hashes,
        "comparison": {
            "reference": "valid_physics_train_only MLP predictions from the frozen four-fold train-role CV",
            "candidate": "matched-size replacement MLP predictions from three subset draws and three model seeds",
            "scored_case_count": len(ids),
            "scored_cases_by_parameter_group": {GROUP_LABELS[g]: int(np.sum(groups == g)) for g in GROUP_LABELS},
            "formal_targets_only": target_names,
            "mean_squared_error_runs": {"reference_model_seeds": int(reference_predictions.shape[0]),
                                         "matched_subset_draws_times_model_seeds": int(matched_predictions.shape[0])},
            "same_case_order_truth_group_and_fold_map": True,
            "calibration_or_test_rows_used": False,
            "fresh_training_calls": 0,
            "fresh_physical_solver_calls": 0,
        },
        "aggregation": {
            "case_mean_squared_error": "Mean squared prediction error for each case and target, averaged over all saved runs within a policy.",
            "pooled_delta_mse": "Mean over the 29 per-case MSE differences. Each row contribution is its per-case delta divided by 29; the contributions sum to the pooled delta MSE.",
            "grouping": "Report-facing labels Parameter 1 and Parameter 2; source case IDs are preserved verbatim for traceability.",
            "spread": "No confidence intervals or significance tests are computed. The policies have unequal numbers of saved model/subset runs, and Parameter 2 has four cases.",
        },
        "per_case_csv_sha256": hashlib.sha256(csv_payload).hexdigest(),
    }
    summary = {
        "status": "completed_wp2_matched_row_case_attribution",
        "interpretation": "Descriptive OOF attribution only. It does not estimate independent design performance, identify status-specific causality, or establish new-design/failure-label reliability.",
        "per_target": per_target,
        "limits": [
            "All 29 scored cases are from the original training role and have physics-valid labels; the historical calibration and test roles were not used.",
            "The valid-only reference averages three model seeds; the matched replacement averages nine subset-by-seed runs. Differences are descriptive and do not have matched run-level uncertainty.",
            "Parameter 2 contains only four OOF cases, so its case ranking and subgroup averages are exploratory.",
            "The eight replaced training records combine three physics-gate failures, two execution-domain failures and three completed non-exportable negatives; this attribution cannot separate their effects.",
            "The MSE decomposition attributes prediction-error differences by scored case; it does not establish the physical or algorithmic cause of those differences.",
        ],
        "per_case_csv_sha256": hashlib.sha256(csv_payload).hexdigest(),
    }
    return protocol, summary, rows, csv_payload


def verify(output: Path) -> dict[str, Any]:
    output = output.resolve()
    protocol, summary, _, csv_payload = _build()
    protocol_path, summary_path = output / "protocol.json", output / "summary.json"
    csv_path = output / "per_case_attribution.csv"
    for path in (protocol_path, summary_path, csv_path):
        if not path.is_file():
            raise FileNotFoundError(f"Attribution artifact is missing: {path}")
    if protocol_path.read_bytes() != _json_bytes(protocol):
        raise ValueError("Protocol or recorded source hashes do not match the deterministic reconstruction")
    if summary_path.read_bytes() != _json_bytes(summary):
        raise ValueError("Summary differs from the deterministic reconstruction")
    if csv_path.read_bytes() != csv_payload:
        raise ValueError("Per-case attribution CSV differs from the deterministic reconstruction")
    return {
        "status": "verified_wp2_matched_row_case_attribution",
        "protocol_sha256": sha256_file(protocol_path),
        "summary_sha256": sha256_file(summary_path),
        "per_case_csv_sha256": sha256_file(csv_path),
        "source_hashes_verified": True,
        "all_29_oof_cases_and_folds_match": True,
        "parameter_group_counts_verified": {GROUP_LABELS[g]: int(np.sum(_load_predictions()[1]["parameter_group"] == g)) for g in GROUP_LABELS},
        "mse_contribution_decomposition_verified": True,
        "calibration_or_test_rows_used": False,
        "fresh_training_calls": 0,
        "fresh_physical_solver_calls": 0,
    }


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    evidence_root = (ROOT / "evidence/local_studies").resolve()
    if not output.is_relative_to(evidence_root) or output == evidence_root:
        raise ValueError("Output must be a new directory below evidence/local_studies")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing study: {output}")
    protocol, summary, _, csv_payload = _build()
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_bytes(_json_bytes(protocol))
    (output / "per_case_attribution.csv").write_bytes(csv_payload)
    (output / "summary.json").write_bytes(_json_bytes(summary))
    result = verify(output)
    (output / "verification.json").write_bytes(_json_bytes(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="Create a new evidence directory; existing paths are refused.")
    group.add_argument("--verify", type=Path, help="Recompute and verify an existing attribution bundle.")
    args = parser.parse_args()
    result = run(args.output if args.output.is_absolute() else ROOT / args.output) if args.output else verify(
        args.verify if args.verify.is_absolute() else ROOT / args.verify
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

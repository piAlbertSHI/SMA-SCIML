"""Audit whether HRO SMA regressions align with fold-local input support.

This is a descriptive, verify-only analysis of the already completed
Parameter 1/Parameter 2 leave-one-condition-out screen. It reuses the existing
archive and saved cross-validation metrics; it does not train models, run the
physical solver, or access the reserved three-cycle cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .hro_parameter_sma_condition_cv import GROUPS, _id_hash, _load_data


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evidence/local_studies/hro_parameter_sma_condition_cv_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_parameter_sma_support_distance_20261201_r1"
FEATURES = (
    "radius_mm",
    "wall_thickness_um",
    "peak_pressure_MPa",
    "flush_volume_target_ratio",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _controls(control: np.ndarray) -> np.ndarray:
    values = np.asarray(control, dtype=np.float64).copy()
    if values.ndim != 2 or values.shape[1] < 4:
        raise ValueError(f"Expected at least four recorded controls; got shape {values.shape}")
    # The audited archive stores nine continuous controls. The first four are
    # the geometry and operating controls used in the published failure map.
    values = values[:, :4]
    values[:, 0] *= 1000.0
    values[:, 1] *= 1e6
    values[:, 2] /= 1e6
    return values


def build_summary() -> dict[str, Any]:
    summary_path = SOURCE / "summary.json"
    protocol_path = SOURCE / "protocol.json"
    source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    source_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if source_summary.get("status") != "completed_parameter_sma_condition_cv":
        raise ValueError("Source condition-level CV is not complete")
    if source_summary.get("fresh_solver_calls") != 0:
        raise ValueError("Source CV unexpectedly used the physical solver")
    if source_protocol.get("data_policy", {}).get("three_cycle_cases_used") is not False:
        raise ValueError("Source CV did not explicitly exclude the reserved three-cycle cohort")

    arrays, by_group, ids, archive = _load_data()
    controls = _controls(arrays["control"].numpy())
    if len(ids) != 10 or any(len(by_group[group]) != 5 for group in GROUPS):
        raise ValueError("Expected ten two-cycle conditions, five in each Parameter Set")
    id_to_index = {case_id: index for index, case_id in enumerate(ids)}

    records: list[dict[str, Any]] = []
    for group in GROUPS:
        group_ids = by_group[group]
        group_rows = [row for row in source_summary["fold_results"]
                      if row["parameter_label"] == group]
        metric = source_summary["aggregate"][group]["metrics"]
        late_changes = metric["c2s4_sma_late_K"]["fold_relative_changes"]
        seed_improvements = metric["c2s4_sma_late_K"]["fold_seed_improvement_counts"]
        c2_future_changes = metric["c2s4_sma_future_K"]["fold_relative_changes"]
        c1_future_changes = metric["c1s4_sma_future_K"]["fold_relative_changes"]
        full_field_changes = metric["c2s4_full_field_future_K"]["fold_relative_changes"]
        group_records = []

        for fold, heldout_id in enumerate(group_ids, start=1):
            heldout_hash = _id_hash(heldout_id)
            fold_rows = [row for row in group_rows if row["fold"] == fold]
            if len(fold_rows) != 3 or {row["seed"] for row in fold_rows} != {20261121, 20261122, 20261123}:
                raise ValueError(f"Unexpected seed rows for {group} fold {fold}")
            if {row["heldout_condition_sha256"] for row in fold_rows} != {heldout_hash}:
                raise ValueError(f"Held-out condition mismatch for {group} fold {fold}")

            train_ids = [case_id for case_id in group_ids if case_id != heldout_id]
            train_indices = np.asarray([id_to_index[case_id] for case_id in train_ids], dtype=int)
            heldout_index = id_to_index[heldout_id]
            train_x = controls[train_indices]
            heldout_x = controls[heldout_index]
            scale = train_x.std(axis=0, ddof=0)
            scale = np.where(scale > 1e-12, scale, 1.0)
            distances = np.linalg.norm((train_x - heldout_x) / scale, axis=1)
            nearest = int(np.argmin(distances))
            outside = [
                FEATURES[index]
                for index in range(len(FEATURES))
                if heldout_x[index] < train_x[:, index].min()
                or heldout_x[index] > train_x[:, index].max()
            ]
            values = {name: float(heldout_x[index]) for index, name in enumerate(FEATURES)}
            group_records.append({
                "parameter_label": group,
                "fold": fold,
                "heldout_condition_sha256": heldout_hash,
                "controls": values,
                "nearest_training_condition_sha256": _id_hash(train_ids[nearest]),
                "nearest_training_distance_in_fold_sd_units": float(distances[nearest]),
                "median_training_distance_in_fold_sd_units": float(np.median(distances)),
                "controls_outside_training_univariate_ranges": outside,
                "late_c2s4_sma_rmse_relative_change": float(late_changes[fold - 1]),
                "late_c2s4_sma_improved_seeds": int(seed_improvements[fold - 1]),
                "c1s4_sma_future_rmse_relative_change": float(c1_future_changes[fold - 1]),
                "c2s4_sma_future_rmse_relative_change": float(c2_future_changes[fold - 1]),
                "c2s4_full_field_future_rmse_relative_change": float(full_field_changes[fold - 1]),
            })

        ordered = sorted(group_records,
                         key=lambda row: row["nearest_training_distance_in_fold_sd_units"],
                         reverse=True)
        for rank, row in enumerate(ordered, start=1):
            row["within_group_distance_rank_high_to_low"] = rank
        records.extend(sorted(group_records, key=lambda row: row["fold"]))

    failure_rows = [row for row in records
                    if row["late_c2s4_sma_rmse_relative_change"] > 0.0]
    highest_distance_failures = [row for row in failure_rows
                                 if row["within_group_distance_rank_high_to_low"] == 1]
    return {
        "status": "completed_hro_parameter_sma_support_distance_audit",
        "interpretation_scope": (
            "Descriptive analysis of the already inspected ten-condition internal CV cohort; "
            "not an independent risk calibration, model-selection gate, or causal analysis."
        ),
        "source_study": SOURCE.relative_to(ROOT).as_posix(),
        "source_hashes": {
            "summary.json": _sha256(summary_path),
            "protocol.json": _sha256(protocol_path),
            "derived_multicycle_cases.npz": archive["hashes"]["derived_multicycle_cases.npz"],
            "archive_audit.json": archive["hashes"]["archive_audit.json"],
        },
        "cohort": {
            "conditions": len(ids),
            "conditions_per_parameter_set": 5,
            "three_cycle_cases_used": False,
            "internal_cv_labels_reused": True,
            "official_test_labels_loaded": False,
        },
        "distance_definition": {
            "metric": "Euclidean distance after feature-wise standardization",
            "features": list(FEATURES),
            "standardization": "mean and population standard deviation computed from the four fold-training conditions only",
            "nearest_neighbor": "nearest of the four fold-training conditions within the same Parameter Set",
            "distance_ranks_are_within_parameter_set": True,
            "limitations": [
                "Only five conditions are available per Parameter Set.",
                "Feature-wise scaling does not model correlation among controls.",
                "A control can be inside every training min-max range and still be far from the observed joint support.",
            ],
        },
        "records": records,
        "summary": {
            "late_sma_regressed_folds": len(failure_rows),
            "regressed_folds_ranked_farthest_within_group": len(highest_distance_failures),
            "regression_folds": [
                f"{row['parameter_label']} fold {row['fold']}" for row in failure_rows
            ],
            "decision": (
                "Nearest-training-condition distance flags some, but not all, failed folds; "
                "it is not adequate as a standalone abstention rule."
            ),
            "model_training_calls": 0,
            "physical_solver_calls": 0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("Output must remain inside the repository") from error
    if output.exists():
        raise FileExistsError(f"Preserving existing evidence directory: {output}")

    summary = build_summary()
    output.mkdir(parents=True)
    protocol = {
        "status": "prepared_hro_parameter_sma_support_distance_audit",
        "purpose": "Measure fold-local distance between each held-out condition and the same-Parameter-Set fitting conditions.",
        "data_policy": {
            "reuse_existing_two_cycle_archive": True,
            "reuse_existing_internal_cv_metrics": True,
            "new_model_training_calls": 0,
            "fresh_physical_solver_calls": 0,
            "three_cycle_cases_used": False,
            "official_test_labels_loaded": False,
            "github_push": False,
        },
        "distance_definition": summary["distance_definition"],
        "source_study": summary["source_study"],
        "source_hashes": summary["source_hashes"],
    }
    protocol_path = output / "protocol.json"
    summary_path = output / "summary.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8", newline="\n")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8", newline="\n")
    verification = {
        "status": "verified_hro_parameter_sma_support_distance_audit",
        "protocol_sha256": _sha256(protocol_path),
        "summary_sha256": _sha256(summary_path),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "source_summary_sha256": summary["source_hashes"]["summary.json"],
        "records_recomputed": len(summary["records"]),
        "model_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "official_test_labels_loaded": False,
    }
    (output / "verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n"
    )
    print(json.dumps(verification, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

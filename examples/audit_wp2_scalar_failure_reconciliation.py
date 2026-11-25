"""Reconcile failure/status labels for the curated 63-case scalar snapshot.

The scalar snapshot predates the current paper220 case index and contains six
case IDs that were removed from that export after deterministic attrition. This
audit joins the 57 available case-index rows and the six attrition-ledger rows,
checks the shared scalar features, and reports which finite target rows are
physics-invalid. It never imputes a label and never calls a solver.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, write


DEFAULT_SOLVER_REPO = ROOT.parent.parent / "gx101r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125"
FEATURE_KEYS = (
    "radius_m",
    "thickness_m",
    "pressure_Pa",
    "flush_volume_target_ratio",
    "exchange_duration_s",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _material_from_features(row: np.ndarray, feature_names: list[str]) -> str | None:
    values = {name: float(row[index]) for index, name in enumerate(feature_names)}
    rec_a = values.get("material_recA", 0.0)
    rec_as = values.get("material_recAs", values.get("material_recAS", 0.0))
    if np.isclose(rec_a, 1.0) and np.isclose(rec_as, 0.0):
        return "recA"
    if np.isclose(rec_as, 1.0) and np.isclose(rec_a, 0.0):
        return "recAs"
    return None


def _scalar_row(snapshot: dict[str, np.ndarray], index: int) -> dict[str, object]:
    case_id = str(snapshot["case_ids"][index])
    feature_names = snapshot["feature_names"].astype(str).tolist()
    return {
        "case_id": case_id,
        "split": str(snapshot["split"][index]),
        "features": {
            name: float(snapshot["x"][index, feature_names.index(name)])
            for name in FEATURE_KEYS
        },
        "material_id": _material_from_features(snapshot["x"][index], feature_names),
        "target_values_finite": bool(np.isfinite(snapshot["y"][index]).all()),
    }


def run(output: Path = DEFAULT_OUTPUT, solver_repo: Path = DEFAULT_SOLVER_REPO) -> dict[str, object]:
    output = Path(output).resolve()
    solver_repo = Path(solver_repo).resolve()
    if output.exists():
        raise FileExistsError("use a new WP2 scalar failure-reconciliation directory")
    scalar_path = ROOT / "data/scalar63.npz"
    case_index_path = solver_repo / "SciML/datasets/v1.1-paper220/case_index.csv"
    ledger_path = solver_repo / "SciML/configs/wp1_v11_paper220_attrition_ledger.json"
    if not case_index_path.is_file() or not ledger_path.is_file():
        raise FileNotFoundError("paper220 case index or attrition ledger is unavailable")

    with np.load(scalar_path, allow_pickle=False) as loaded:
        snapshot = {key: loaded[key].copy() for key in loaded.files}
    scalar_ids = snapshot["case_ids"].astype(str).tolist()
    if len(scalar_ids) != len(set(scalar_ids)):
        raise ValueError("scalar63 contains duplicate case IDs")
    case_rows = _read_csv(case_index_path)
    case_by_id = {row["case_id"]: row for row in case_rows}
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger_entries = ledger.get("entries", [])
    ledger_by_id = {str(row["case_id"]): row for row in ledger_entries}

    matched_case_index = [case_id for case_id in scalar_ids if case_id in case_by_id]
    missing_case_index = [case_id for case_id in scalar_ids if case_id not in case_by_id]
    matched_ledger = [case_id for case_id in missing_case_index if case_id in ledger_by_id]
    unresolved = [case_id for case_id in missing_case_index if case_id not in ledger_by_id]
    if unresolved:
        raise ValueError(f"unresolved scalar case IDs: {unresolved}")
    if set(missing_case_index) != set(matched_ledger):
        raise ValueError("missing case-index IDs and ledger IDs do not match")

    feature_mismatches: list[dict[str, object]] = []
    labels: list[dict[str, object]] = []
    scalar_index = {case_id: index for index, case_id in enumerate(scalar_ids)}
    for case_id in matched_case_index:
        index = scalar_index[case_id]
        scalar = _scalar_row(snapshot, index)
        case = case_by_id[case_id]
        for key in FEATURE_KEYS:
            expected = float(case[key])
            actual = float(scalar["features"][key])
            if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
                feature_mismatches.append({
                    "case_id": case_id,
                    "field": key,
                    "scalar": actual,
                    "case_index": expected,
                })
        material_match = str(scalar["material_id"]).lower() == str(case["material_id"]).lower()
        if not material_match:
            feature_mismatches.append({
                "case_id": case_id,
                "field": "material_id",
                "scalar": scalar["material_id"],
                "case_index": case["material_id"],
            })
        physics_ok = str(case["physics_ok"]).lower() == "true"
        valid = bool(
            str(case["run_ok"]).lower() == "true"
            and physics_ok
            and str(case["observation_contract_ok"]).lower() == "true"
            and str(case["paper_grade_valid"]).lower() == "true"
        )
        labels.append({
            **scalar,
            "label_source": "paper220_case_index",
            "failure_label": "valid_physics_case" if valid else "physics_invalid_case_index",
            "run_ok": str(case["run_ok"]).lower() == "true",
            "physics_ok": physics_ok,
            "observation_contract_ok": str(case["observation_contract_ok"]).lower() == "true",
            "paper_grade_valid": str(case["paper_grade_valid"]).lower() == "true",
            "validation_warnings": case["validation_warnings"],
        })

    for case_id in matched_ledger:
        index = scalar_index[case_id]
        scalar = _scalar_row(snapshot, index)
        entry = ledger_by_id[case_id]
        disposition = str(entry.get("disposition", ""))
        if disposition not in {"terminal_execution_domain_failure", "completed_nonexportable_negative"}:
            raise ValueError(f"unexpected attrition disposition for {case_id}: {disposition}")
        labels.append({
            **scalar,
            "label_source": "paper220_attrition_ledger",
            "failure_label": "execution_domain_failure" if disposition == "terminal_execution_domain_failure" else "completed_nonexportable_negative",
            "disposition": disposition,
            "stage": entry.get("stage"),
            "negative_gate": entry.get("negative_gate"),
            "repeated_identifier": entry.get("repeated_identifier"),
            "evidence_file_count": len(entry.get("evidence_files", entry.get("attempts", []))),
        })

    labels.sort(key=lambda row: scalar_index[str(row["case_id"])])
    if len(labels) != len(scalar_ids) or {row["case_id"] for row in labels} != set(scalar_ids):
        raise ValueError("label reconciliation is not one-to-one")
    if feature_mismatches:
        raise ValueError(f"feature mismatch count: {len(feature_mismatches)}")

    invalid = [row for row in labels if row["failure_label"] != "valid_physics_case"]
    counts_by_split = Counter(str(row["split"]) for row in invalid)
    counts_by_label = Counter(str(row["failure_label"]) for row in invalid)
    report = {
        "status": "verified_scalar63_failure_labels_reconciled",
        "source_snapshots": {
            "scalar63": "data/scalar63.npz",
            "paper220_case_index": str(case_index_path.relative_to(solver_repo)).replace("\\", "/"),
            "paper220_attrition_ledger": str(ledger_path.relative_to(solver_repo)).replace("\\", "/"),
        },
        "source_sha256": {
            "data/scalar63.npz": _sha(scalar_path),
            "paper220_case_index.csv": _sha(case_index_path),
            "wp1_v11_paper220_attrition_ledger.json": _sha(ledger_path),
        },
        "scalar_case_count": len(scalar_ids),
        "case_index_row_count": len(case_rows),
        "case_index_match_count": len(matched_case_index),
        "attrition_ledger_match_count": len(matched_ledger),
        "unresolved_case_count": len(unresolved),
        "feature_mismatch_count": len(feature_mismatches),
        "valid_physics_case_count": len(labels) - len(invalid),
        "invalid_case_count": len(invalid),
        "invalid_case_counts_by_label": dict(counts_by_label),
        "invalid_case_counts_by_split": dict(counts_by_split),
        "invalid_cases": invalid,
        "all_case_labels": labels,
        "target_policy": {
            "finite_target_rows_preserved": bool(all(bool(row["target_values_finite"]) for row in labels)),
            "invalid_targets_imputed": False,
            "invalid_rows_allowed_in_physics_valid_claims": False,
            "interpretation": "Historical scalar targets remain available for traceability, but nine reconciled invalid cases are excluded from physics-valid performance claims. This audit does not rewrite scalar63 or retrain a model.",
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True, exist_ok=False)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "scalar_case_count": report["scalar_case_count"],
        "valid_physics_case_count": report["valid_physics_case_count"],
        "invalid_case_count": report["invalid_case_count"],
        "unresolved_case_count": report["unresolved_case_count"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--solver-repo", type=Path, default=DEFAULT_SOLVER_REPO)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.solver_repo), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

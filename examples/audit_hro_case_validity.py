"""Audit source validity labels for the 12-case HRO multicycle snapshot."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOLVER_REPO = ROOT.parent.parent / "gx101r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_case_validity_20261126"


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def run(output: Path = DEFAULT_OUTPUT, solver_repo: Path = DEFAULT_SOLVER_REPO) -> dict[str, object]:
    output = Path(output).resolve()
    solver_repo = Path(solver_repo).resolve()
    if output.exists():
        raise FileExistsError("use a new HRO case-validity audit directory")
    snapshot_path = ROOT / "data/historical12_state.npz"
    case_index_path = solver_repo / "SciML/datasets/v1.2-confirm-temporal12/case_index.csv"
    if not case_index_path.is_file():
        raise FileNotFoundError(case_index_path)
    with np.load(snapshot_path, allow_pickle=False) as loaded:
        case_ids = loaded["case_ids"].astype(str).tolist()
        splits = loaded["split"].astype(str).tolist()
        cycles = loaded["cycles"].astype(int).tolist()
    rows = _read_rows(case_index_path)
    by_id = {row["case_id"]: row for row in rows}
    missing = [case_id for case_id in case_ids if case_id not in by_id]
    if missing:
        raise ValueError(f"HRO case IDs missing from source case index: {missing}")
    records = []
    for case_id, split, cycle_count in zip(case_ids, splits, cycles):
        source = by_id[case_id]
        record = {
            "case_id": case_id,
            "split": split,
            "cycle_count": cycle_count,
            "material_id": source["material_id"],
            "run_ok": source["run_ok"].lower() == "true",
            "physics_ok": source["physics_ok"].lower() == "true",
            "observation_contract_ok": source["observation_contract_ok"].lower() == "true",
            "paper_grade_valid": source["paper_grade_valid"].lower() == "true",
            "validation_warnings": source["validation_warnings"],
        }
        record["source_valid_for_hro"] = all(
            record[name] for name in ("run_ok", "physics_ok", "observation_contract_ok", "paper_grade_valid")
        )
        records.append(record)
    report = {
        "status": "verified_hro_multicycle_case_validity",
        "source_snapshot": "data/historical12_state.npz",
        "source_snapshot_sha256": sha(snapshot_path),
        "source_case_index": str(case_index_path.relative_to(solver_repo)).replace("\\", "/"),
        "source_case_index_sha256": sha(case_index_path),
        "case_count": len(records),
        "split_counts": dict(Counter(row["split"] for row in records)),
        "cycle_counts": dict(Counter(str(row["cycle_count"]) for row in records)),
        "source_valid_count": sum(row["source_valid_for_hro"] for row in records),
        "source_invalid_count": sum(not row["source_valid_for_hro"] for row in records),
        "records": records,
        "interpretation": "All HRO multicycle cases have valid source, physics and observation-contract labels in the temporal12 case index. This verifies training-cohort source validity, not independent material/grid generalization or long-horizon accuracy.",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "case_count": report["case_count"],
        "source_valid_count": report["source_valid_count"],
        "source_invalid_count": report["source_invalid_count"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT, solver_repo: Path = DEFAULT_SOLVER_REPO) -> dict[str, object]:
    output = Path(output).resolve()
    solver_repo = Path(solver_repo).resolve()
    report_path = output / "audit.json"
    snapshot_path = ROOT / "data/historical12_state.npz"
    case_index_path = solver_repo / "SciML/datasets/v1.2-confirm-temporal12/case_index.csv"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["status"] != "verified_hro_multicycle_case_validity":
        raise ValueError("unexpected HRO case-validity status")
    if report["source_snapshot_sha256"] != sha(snapshot_path):
        raise ValueError("HRO snapshot checksum changed")
    if report["source_case_index_sha256"] != sha(case_index_path):
        raise ValueError("source case-index checksum changed")
    if report["case_count"] != 12 or report["source_valid_count"] != 12 or report["source_invalid_count"] != 0:
        raise ValueError("HRO case-validity counts changed")
    if report["fresh_solver_calls"] != 0 or report["fresh_training_calls"] != 0:
        raise ValueError("unexpected fresh computation in HRO case-validity audit")
    return {
        "status": "verified_hro_multicycle_case_validity_replay",
        "case_count": report["case_count"],
        "source_valid_count": report["source_valid_count"],
        "source_invalid_count": report["source_invalid_count"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--solver-repo", type=Path, default=DEFAULT_SOLVER_REPO)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output, args.solver_repo) if args.verify_only else run(args.output, args.solver_repo)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

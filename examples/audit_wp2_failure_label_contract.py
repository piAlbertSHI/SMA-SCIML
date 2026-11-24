"""Audit whether the curated 63-case scalar snapshot has failure labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from SciML.evaluation.failure_label_contract import audit_binding
from .multicycle_multistep import ROOT


DEFAULT_SOLVER_REPO = ROOT.parent.parent / "gx101r1"


def run(output: Path, solver_repo: Path = DEFAULT_SOLVER_REPO) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new WP2 failure-label audit directory: {output}")
    with np.load(Path("data/scalar63.npz"), allow_pickle=False) as snapshot:
        case_ids = snapshot["case_ids"].astype(str).tolist()
    binding = audit_binding(case_ids, {})
    events_path = solver_repo / "SciML/datasets/v1.0/failure_events.csv"
    event_case_ids: list[str] = []
    if events_path.is_file():
        with events_path.open(encoding="utf-8-sig", newline="") as handle:
            event_case_ids = [str(row.get("physical_case_id", "")).strip() for row in csv.DictReader(handle)]
    overlap = sorted(set(case_ids) & set(event_case_ids))
    report = {
        "status": "verified_scalar63_failure_labels_unbound",
        "source": "data/scalar63.npz",
        "binding": binding,
        "archived_failure_event_source": events_path.relative_to(solver_repo).as_posix() if events_path.is_file() else None,
        "archived_failure_event_rows": len(event_case_ids),
        "archived_failure_event_overlap_count": len(overlap),
        "archived_failure_event_overlap_case_ids": overlap,
        "archived_failure_event_join_available": bool(overlap),
        "static_failure_archive_is_separate": True,
        "failure_label_imputation": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "The 63-case scalar snapshot has no bound failure-label column and has no case-id overlap with the archived failure-event source. Missing labels remain unresolved and are not converted into passing outcomes.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solver-repo", type=Path, default=DEFAULT_SOLVER_REPO)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.solver_repo), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

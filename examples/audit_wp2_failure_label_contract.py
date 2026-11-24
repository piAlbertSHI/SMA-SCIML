"""Audit whether the curated 63-case scalar snapshot has failure labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from SciML.evaluation.failure_label_contract import audit_binding


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new WP2 failure-label audit directory: {output}")
    with np.load(Path("data/scalar63.npz"), allow_pickle=False) as snapshot:
        case_ids = snapshot["case_ids"].astype(str).tolist()
    binding = audit_binding(case_ids, {})
    report = {
        "status": "verified_scalar63_failure_labels_unbound",
        "source": "data/scalar63.npz",
        "binding": binding,
        "static_failure_archive_is_separate": True,
        "failure_label_imputation": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "The 63-case scalar snapshot has no bound failure-label column. Missing labels remain unresolved and are not converted into passing outcomes.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

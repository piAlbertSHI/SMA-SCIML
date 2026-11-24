"""Audit historical material, geometry and horizon coverage without simulation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def counts(values: list[object]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(Counter(values).items(), key=lambda item: str(item[0]))}


def run(dataset_root: Path, repo: Path, output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new coverage-audit directory: {output}")
    case_path = dataset_root / "case_index.csv"
    cycle_path = dataset_root / "cycle_index.csv"
    if not case_path.exists() or not cycle_path.exists():
        raise FileNotFoundError("dataset root must contain case_index.csv and cycle_index.csv")
    case_rows = rows(case_path)
    cycle_rows = rows(cycle_path)
    if len(case_rows) != len(cycle_rows):
        raise ValueError("case and cycle row counts differ")
    state_path = repo / "data/historical12_state.npz"
    with np.load(state_path, allow_pickle=False) as state:
        state_case_ids = state["case_ids"].tolist()
        state_cycles = state["cycles"].astype(int).tolist()
        state_splits = state["split"].tolist()

    def material(case_id: str) -> str:
        lower = case_id.lower()
        return "recAs" if "_recas_" in lower else "recA" if "_reca_" in lower else "unknown"

    raw_materials = [row["material_id"] for row in case_rows]
    raw_geometries = [(float(row["radius_m"]), float(row["thickness_m"])) for row in case_rows]
    raw_pairs = [(row["material_id"], float(row["radius_m"]), float(row["thickness_m"])) for row in case_rows]
    coverage = {
        "archived_63_case_corpus": {
            "case_count": len(case_rows),
            "material_counts": counts(raw_materials),
            "radius_m": sorted({value[0] for value in raw_geometries}),
            "thickness_m": sorted({value[1] for value in raw_geometries}),
            "geometry_pair_counts": counts([f"{r:g}x{t:g}" for r, t in raw_geometries]),
            "material_geometry_pair_counts": counts([f"{m}:{r:g}x{t:g}" for m, r, t in raw_pairs]),
            "exchange_duration_s": counts([float(row["exchange_duration_s"]) for row in case_rows]),
            "cycle_count": counts([int(row["cycle_count"]) for row in case_rows]),
            "physics_ok_count": int(sum(row["physics_ok"] == "True" for row in case_rows)),
            "paper_grade_valid_count": int(sum(row["paper_grade_valid"] == "True" for row in case_rows)),
            "source_case_index_sha256": sha256(case_path),
            "source_cycle_index_sha256": sha256(cycle_path),
        },
        "historical_12_case_multicycle_snapshot": {
            "case_count": len(state_case_ids),
            "material_counts": counts([material(case_id) for case_id in state_case_ids]),
            "cycle_count": counts(state_cycles),
            "split_counts": counts(state_splits),
            "three_cycle_case_count": int(sum(cycle == 3 for cycle in state_cycles)),
            "state_snapshot_sha256": sha256(state_path),
        },
        "generalization_boundary": {
            "material_holdout_verified": False,
            "independent_grid_verified": False,
            "independent_thickness_ratio_verified": False,
            "longer_than_three_cycle_verified": False,
            "experimental_or_FE_cross_validation": False,
            "interpretation": "Coverage is descriptive for the archived cohorts. recA/recAs comparisons are material-conditioned diagnostics, not unseen-material validation.",
        },
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.dataset_root, args.repo, args.output)
    print(json.dumps({"status": "completed_dataset_coverage_audit", "fresh_solver_calls": result["fresh_solver_calls"]}, indent=2))


if __name__ == "__main__":
    main()

"""Three-seed confirmation wrapper for the graph operator research branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .train_graph_operator_existing import run


def run_confirmation(output: Path, seeds: tuple[int, ...], updates: int) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new graph-operator confirmation directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    reports = [run(output / f"s{seed}", seed=seed, updates=updates) for seed in seeds]
    metrics = [report["metrics"] for report in reports]
    keys = ("test_field_rmse_K", "test_persistence_rmse_K", "test_sma_rmse_K", "test_htf_rmse_K", "entry_max_abs_error_K")
    aggregate = {key: {"mean": float(np.mean([row[key] for row in metrics])), "sd": float(np.std([row[key] for row in metrics], ddof=1)) if len(metrics) > 1 else 0.0, "values": [row[key] for row in metrics]} for key in keys}
    summary = {"status": "completed_graph_operator_three_seed_confirmation", "seeds": list(seeds), "updates_per_seed": updates, "fresh_solver_calls": 0, "aggregate": aggregate, "scope": "Observed-entry held-out field experiment. No autonomous rollout or transfer claim."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="20261121,20261122,20261123")
    parser.add_argument("--updates", type=int, default=150)
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    print(json.dumps(run_confirmation(args.output, seeds, args.updates), indent=2))


if __name__ == "__main__":
    main()

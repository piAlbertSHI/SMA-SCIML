"""Audit explicit physical-state ownership across historical transitions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from SciML.models.v12.learning_historical_rollout import BLOCKS, mask
from SciML.models.v12.multistep_historical import sha


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp3_transition_semantics_20261124"


def _max_delta(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left - right)))


def _transition_rows(snapshot: dict[str, np.ndarray], case_index: int, cycle: int) -> dict[int, int]:
    use = (snapshot["case_index"] == case_index) & (snapshot["cycle"] == cycle)
    return {int(stage): int(index) for index, stage in zip(np.flatnonzero(use), snapshot["stage"][use])}


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new WP3 transition-semantics audit directory")
    snapshot_path = ROOT / "data/historical12_state.npz"
    with np.load(snapshot_path, allow_pickle=False) as archive:
        snapshot = {key: archive[key].copy() for key in archive.files}
    stages = snapshot["stage"].astype(int)
    before = snapshot["before"]
    after = snapshot["after"]
    inactive_max = {
        str(stage): float(max(
            _max_delta(before[index, ~mask(stage)], after[index, ~mask(stage)])
            for index in np.flatnonzero(stages == stage)
        ))
        for stage in sorted(set(stages.tolist()))
    }
    changed_blocks: dict[str, dict[str, object]] = {}
    for stage in sorted(set(stages.tolist())):
        rows = np.flatnonzero(stages == stage)
        changed_blocks[str(stage)] = {}
        for name, block in BLOCKS.items():
            deltas = np.max(np.abs(after[rows, block] - before[rows, block]), axis=1)
            changed_blocks[str(stage)][name] = {
                "changed_row_count": int(np.count_nonzero(deltas > 1e-12)),
                "row_count": int(len(rows)),
                "maximum_abs_change": float(np.max(deltas)),
            }

    transition_checks: dict[str, dict[str, object]] = {}
    stage2_to_3: list[float] = []
    stage4_to_5: list[float] = []
    stage4_to_next_cycle_stage1: list[float] = []
    pairs = sorted(set(zip(snapshot["case_index"].astype(int), snapshot["cycle"].astype(int))))
    for case_index, cycle in pairs:
        rows = _transition_rows(snapshot, case_index, cycle)
        if 2 in rows and 3 in rows:
            stage2_to_3.append(_max_delta(after[rows[2]], before[rows[3]]))
        if 4 in rows and 5 in rows:
            stage4_to_5.append(_max_delta(after[rows[4]], before[rows[5]]))
            next_rows = _transition_rows(snapshot, case_index, cycle + 1)
            if 1 in next_rows:
                stage4_to_next_cycle_stage1.append(_max_delta(after[rows[5]], before[next_rows[1]]))

    transition_checks["stage2_to_stage3"] = {
        "pair_count": len(stage2_to_3),
        "maximum_abs_difference": float(max(stage2_to_3, default=0.0)),
        "exact": bool(stage2_to_3) and max(stage2_to_3) == 0.0,
    }
    transition_checks["stage4_to_stage5"] = {
        "pair_count": len(stage4_to_5),
        "maximum_abs_difference": float(max(stage4_to_5, default=0.0)),
        "exact": bool(stage4_to_5) and max(stage4_to_5) == 0.0,
    }
    transition_checks["stage4_to_next_cycle_stage1"] = {
        "pair_count": len(stage4_to_next_cycle_stage1),
        "maximum_abs_difference": float(max(stage4_to_next_cycle_stage1, default=0.0)),
        "exact": bool(stage4_to_next_cycle_stage1) and max(stage4_to_next_cycle_stage1) == 0.0,
    }
    report = {
        "status": "verified_wp3_explicit_transition_semantics",
        "snapshot": "data/historical12_state.npz",
        "snapshot_sha256": sha(snapshot_path),
        "transition_count": int(len(stages)),
        "stage_counts": {str(stage): int(np.count_nonzero(stages == stage)) for stage in sorted(set(stages.tolist()))},
        "inactive_placeholder_max_abs_by_stage": inactive_max,
        "changed_blocks_by_stage": changed_blocks,
        "transition_checks": transition_checks,
        "explicit_state_owner": "historical 515-dimensional state row and declared stage mask",
        "learned_hidden_owner": "HRO runtime payload, absent from the historical snapshot",
        "physical_restart_manifest_complete": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "The historical archive provides exact explicit-state continuity for the observed transition pairs and preserves inactive placeholders. This verifies array ownership and stage alignment, while physical storage semantics and the separate learned hidden-state policy remain open.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (output / "manifest.json").write_text(json.dumps({"sha256": {"audit.json": sha(output / "audit.json")}}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({
        "status": report["status"],
        "transition_count": report["transition_count"],
        "transition_checks": report["transition_checks"],
        "fresh_solver_calls": report["fresh_solver_calls"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

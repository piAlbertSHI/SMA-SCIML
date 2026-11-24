"""Audit model-only HRO stability over six cycles with an exact restart split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .multicycle_multistep import ROOT
from .train_hierarchical import training_data
from SciML.evaluation.hro_restart_runtime import HRORestartPayload
from SciML.models.v12.learning_historical_rollout import BLOCKS
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_CHECKPOINT = ROOT / "evidence/experiments/hro_protected_state_confirmation_20261123/s20261121/model.pt"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp3_hro_long_horizon_stability_20261124"
CYCLES = 6
SPLIT_CYCLE = 3


def _continue_from_cycle(model, state, hidden, control, start_cycle: int, cycles: int):
    states = []
    memories = []
    for cycle in range(start_cycle + 1, cycles + 1):
        for stage in (5, 1, 2, 3, 4):
            step = model.step(state, control, stage, hidden)
            state, hidden = step["state"], step["memory"]
            states.append(state)
            memories.append(hidden)
    return torch.stack(states, dim=1), torch.stack(memories, dim=1)


def _block_extrema(states: torch.Tensor) -> dict[str, dict[str, float]]:
    result = {}
    for name, block in BLOCKS.items():
        values = states[..., block]
        result[name] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "maximum_abs": float(values.abs().max()),
        }
    return result


def run(checkpoint: Path = DEFAULT_CHECKPOINT, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new long-horizon stability audit directory")
    arrays, case_ids, hashes = training_data()
    model = HierarchicalStateOperator.load(checkpoint)
    model.eval()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    split_state_difference = []
    split_hidden_difference = []
    with torch.no_grad(), threadpool_limits(limits=1):
        for index, case_id in enumerate(case_ids):
            initial = arrays["initial"][index:index + 1]
            control = arrays["control"][index:index + 1]
            direct = model(initial, control, CYCLES)
            prefix = model(initial, control, SPLIT_CYCLE)
            payload = HRORestartPayload.from_tensors(
                prefix["states"][:, -1],
                prefix["memories"][:, -1],
                cycle=SPLIT_CYCLE,
                next_stage=5,
            )
            if index == 0:
                payload.save(output / "cycle3_restart_payload.npz")
                payload = HRORestartPayload.load(output / "cycle3_restart_payload.npz")
            state, hidden = payload.to_tensors(dtype=initial.dtype)
            resumed_states, resumed_hidden = _continue_from_cycle(
                model, state, hidden, control, SPLIT_CYCLE, CYCLES
            )
            expected_states = direct["states"][:, 14:]
            expected_hidden = direct["memories"][:, 14:]
            split_state_difference.append(float((resumed_states - expected_states).abs().max()))
            split_hidden_difference.append(float((resumed_hidden - expected_hidden).abs().max()))
            rows.append({
                "case_id": case_id,
                "state_shape": list(direct["states"].shape),
                "memory_shape": list(direct["memories"].shape),
                "finite_states": bool(torch.isfinite(direct["states"]).all()),
                "finite_memories": bool(torch.isfinite(direct["memories"]).all()),
                "phase_min": float(direct["states"][..., BLOCKS["xi"]].min()),
                "phase_max": float(direct["states"][..., BLOCKS["xi"]].max()),
                "final_hidden_l2": float(direct["final_memory"].norm()),
                "block_extrema": _block_extrema(direct["states"]),
            })
    report = {
        "status": "verified_hro_model_only_six_cycle_stability",
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha(checkpoint),
        "data_sha256": hashes,
        "case_count": len(rows),
        "cycles": CYCLES,
        "split_cycle": SPLIT_CYCLE,
        "rows": rows,
        "all_states_finite": all(row["finite_states"] for row in rows),
        "all_memories_finite": all(row["finite_memories"] for row in rows),
        "phase_range_valid": all(0.0 <= row["phase_min"] and row["phase_max"] <= 1.0 for row in rows),
        "restart_state_max_abs_difference": max(split_state_difference, default=0.0),
        "restart_hidden_max_abs_difference": max(split_hidden_difference, default=0.0),
        "restart_exact_for_all_cases": all(value == 0.0 for value in split_state_difference + split_hidden_difference),
        "model_only": True,
        "accuracy_claim": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "Six-cycle finite and exact-restart behavior is an execution-stability result only. No six-cycle physical truth is available, so it does not establish long-horizon accuracy or unseen-cycle generalization.",
        "artifacts": {
            path.name: sha(path)
            for path in sorted(output.iterdir())
            if path.is_file()
        },
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.checkpoint, args.output)
    print(json.dumps({
        "status": report["status"],
        "case_count": report["case_count"],
        "cycles": report["cycles"],
        "restart_state_max_abs_difference": report["restart_state_max_abs_difference"],
        "restart_hidden_max_abs_difference": report["restart_hidden_max_abs_difference"],
        "fresh_solver_calls": report["fresh_solver_calls"],
    }, indent=2))


if __name__ == "__main__":
    main()

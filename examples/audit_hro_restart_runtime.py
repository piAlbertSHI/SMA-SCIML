"""Verify exact HRO continuation from a persisted state and hidden vector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.evaluation.hro_restart_runtime import HRORestartPayload
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_CHECKPOINT = ROOT / "evidence/experiments/hro_protected_state_confirmation_20261123/s20261121/model.pt"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp3_hro_restart_runtime_20261124"


def _max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left - right).abs().max().detach())


def run(checkpoint: Path = DEFAULT_CHECKPOINT, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new HRO runtime restart audit directory")
    arrays, case_ids, hashes = training_data()
    model = HierarchicalStateOperator.load(checkpoint)
    model.eval()
    initial = arrays["initial"][:1]
    control = arrays["control"][:1]
    with torch.no_grad(), threadpool_limits(limits=1):
        uninterrupted = model(initial, control, 2)
        first_cycle = model(initial, control, 1)
        payload = HRORestartPayload.from_tensors(
            first_cycle["states"][:, -1],
            first_cycle["memories"][:, -1],
            cycle=1,
            next_stage=5,
        )
        output.mkdir(parents=True, exist_ok=False)
        payload_path = output / "restart_payload.npz"
        payload.save(payload_path)
        restored = HRORestartPayload.load(payload_path)
        state, hidden = restored.to_tensors(dtype=initial.dtype)
        resumed_states = []
        resumed_hidden = []
        for stage in (5, 1, 2, 3, 4):
            step = model.step(state, control, stage, hidden)
            state, hidden = step["state"], step["memory"]
            resumed_states.append(state)
            resumed_hidden.append(hidden)
        resumed_states_tensor = torch.stack(resumed_states, dim=1)
        resumed_hidden_tensor = torch.stack(resumed_hidden, dim=1)
        expected_states = uninterrupted["states"][:, 4:9]
        expected_hidden = uninterrupted["memories"][:, 4:9]
        state_difference = _max_abs(resumed_states_tensor, expected_states)
        hidden_difference = _max_abs(resumed_hidden_tensor, expected_hidden)
        if state_difference != 0.0 or hidden_difference != 0.0:
            raise AssertionError("persisted HRO restart does not reproduce uninterrupted continuation")
    report = {
        "status": "verified_hro_runtime_restart_exact",
        "schema": restored.schema,
        "case_id": case_ids[0],
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha(checkpoint),
        "data_sha256": hashes,
        "restart_cycle": restored.cycle,
        "restart_next_stage": restored.next_stage,
        "explicit_state_shape": list(restored.state.shape),
        "learned_hidden_shape": list(restored.hidden.shape),
        "resumed_stage_sequence": [5, 1, 2, 3, 4],
        "state_max_abs_difference": state_difference,
        "hidden_max_abs_difference": hidden_difference,
        "checkpoint_replay_exact": True,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "physical_restart_semantics_closed": False,
        "interpretation": "The HRO runtime can persist and exactly restore its explicit state and learned hidden vector. This verifies model-runtime continuity only and does not close the physical restart or energy ownership contract.",
        "artifacts": {path.name: sha(path) for path in sorted(output.iterdir()) if path.is_file()},
    }
    write(output / "audit.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

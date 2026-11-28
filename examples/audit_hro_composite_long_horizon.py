"""Audit composite-candidate model-only stability through twelve cycles."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.evaluation.hro_restart_runtime import HRORestartPayload
from SciML.models.v12.learning_historical_rollout import BLOCKS
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_SOURCE = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_composite_long_horizon_20261127_r3"
SEEDS = (20261121, 20261122, 20261123)
CYCLES = 12
SPLIT_CYCLE = 6
SUMMARY_SCHEMA_VERSION = 2


def _continue_from_cycle(model, state, hidden, control, start_cycle: int, cycles: int):
    states = []
    memories = []
    for _ in range(start_cycle + 1, cycles + 1):
        for stage in (5, 1, 2, 3, 4):
            step = model.step(state, control, stage, hidden)
            state, hidden = step["state"], step["memory"]
            states.append(state)
            memories.append(hidden)
    return torch.stack(states, dim=1), torch.stack(memories, dim=1)


def _member_report(model, arrays: dict, cycles: int, *, include_growth_ratio: bool = False) -> dict:
    states = []
    memories = []
    split_diffs = []
    with torch.no_grad():
        for index in range(arrays["initial"].shape[0]):
            initial = arrays["initial"][index:index + 1]
            control = arrays["control"][index:index + 1]
            direct = model(initial, control, cycles)
            prefix = model(initial, control, SPLIT_CYCLE)
            payload = HRORestartPayload.from_tensors(
                prefix["states"][:, -1], prefix["memories"][:, -1],
                cycle=SPLIT_CYCLE, next_stage=5,
            )
            state, hidden = payload.to_tensors(dtype=initial.dtype)
            resumed_states, resumed_hidden = _continue_from_cycle(
                model, state, hidden, control, SPLIT_CYCLE, cycles,
            )
            split_diffs.append({
                "state": float((resumed_states - direct["states"][:, SPLIT_CYCLE * 5 - 1:]).abs().max()),
                "memory": float((resumed_hidden - direct["memories"][:, SPLIT_CYCLE * 5 - 1:]).abs().max()),
            })
            states.append(direct["states"])
            memories.append(direct["memories"])
    state_array = torch.cat(states, dim=0).cpu().numpy()
    memory_array = torch.cat(memories, dim=0).cpu().numpy()
    phase = state_array[..., BLOCKS["xi"]]
    per_cycle = {}
    for cycle in range(1, cycles + 1):
        prefix = state_array[:, :cycle * 5 - 1]
        memory_prefix = memory_array[:, :cycle * 5 - 1]
        per_cycle[str(cycle)] = {
            "sma_state_rms_K": float(np.sqrt(np.mean(np.square(prefix[..., BLOCKS["sma_K"]])))),
            "htf4_state_rms_K": float(np.sqrt(np.mean(np.square(prefix[..., BLOCKS["htf4_K"]])))),
            "memory_mean_l2": float(np.linalg.norm(memory_prefix, axis=-1).mean()),
        }
    report = {
        "finite_states": bool(np.isfinite(state_array).all()),
        "finite_memories": bool(np.isfinite(memory_array).all()),
        "phase_min": float(phase.min()),
        "phase_max": float(phase.max()),
        "final_memory_mean_l2": float(np.linalg.norm(memory_array[:, -1], axis=-1).mean()),
        "per_cycle": per_cycle,
        "restart_state_max_abs_difference": max(item["state"] for item in split_diffs),
        "restart_memory_max_abs_difference": max(item["memory"] for item in split_diffs),
        "restart_exact_for_all_cases": all(
            item["state"] == 0.0 and item["memory"] == 0.0 for item in split_diffs
        ),
    }
    if include_growth_ratio:
        report["memory_growth_ratio"] = (
            per_cycle[str(cycles)]["memory_mean_l2"] / per_cycle["1"]["memory_mean_l2"] - 1.0
        )
    return report


def _paths(source: Path) -> dict[int, Path]:
    return {seed: source / f"s{seed}/model.pt" for seed in SEEDS}


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new composite long-horizon audit directory")
    arrays, case_ids, hashes = training_data()
    paths = _paths(source)
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("Composite candidate checkpoint bundle is incomplete")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_long_horizon_audit",
        "source": source.relative_to(ROOT).as_posix(),
        "seeds": list(SEEDS),
        "cycles": CYCLES,
        "split_cycle": SPLIT_CYCLE,
        "case_count": len(case_ids),
        "training_data_sha256": hashes,
        "checkpoint_sha256": {str(seed): sha(path) for seed, path in paths.items()},
        "source_code_sha256": sha(Path(__file__)),
        "summary_schema_version": SUMMARY_SCHEMA_VERSION,
        "model_only": True,
        "accuracy_claim": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }
    write(output / "protocol.json", protocol)
    reports = []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed, path in paths.items():
            reports.append({
                "seed": seed,
                "checkpoint_sha256": sha(path),
                **_member_report(HierarchicalStateOperator.load(path), arrays, CYCLES, include_growth_ratio=True),
            })
    cycle_summary = {}
    for cycle in range(1, CYCLES + 1):
        cycle_summary[str(cycle)] = {
            key: {
                "mean": float(np.mean([row["per_cycle"][str(cycle)][key] for row in reports])),
                "sd": float(np.std([row["per_cycle"][str(cycle)][key] for row in reports], ddof=1)),
                "values": [row["per_cycle"][str(cycle)][key] for row in reports],
            }
            for key in ("sma_state_rms_K", "htf4_state_rms_K", "memory_mean_l2")
        }
    summary = {
        "status": "completed_hro_composite_long_horizon_audit",
        "model_only": True,
        "accuracy_claim": False,
        "reports": reports,
        "cycle_summary": cycle_summary,
        "memory_growth_ratio": {
            "mean": float(np.mean([row["memory_growth_ratio"] for row in reports])),
            "sd": float(np.std([row["memory_growth_ratio"] for row in reports], ddof=1)),
            "values": [row["memory_growth_ratio"] for row in reports],
            "interpretation": "Descriptive hidden-state growth from cycle 1 to cycle 12. It is a stability-risk signal and has no physical-accuracy threshold.",
        },
        "all_states_finite": all(row["finite_states"] for row in reports),
        "all_memories_finite": all(row["finite_memories"] for row in reports),
        "phase_range_valid": all(0.0 <= row["phase_min"] and row["phase_max"] <= 1.0 for row in reports),
        "restart_exact_for_all_cases": all(row["restart_exact_for_all_cases"] for row in reports),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "interpretation": "Twelve-cycle finite and exact-restart behavior is a model-only execution diagnostic. It does not establish long-horizon physical accuracy or unseen-cycle generalization.",
        "artifacts": {path.relative_to(output).as_posix(): sha(path) for path in sorted(output.rglob("*")) if path.is_file() and path.name != "summary.json"},
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "seed_count": len(reports),
        "case_count": len(case_ids),
        "cycles": CYCLES,
        "all_states_finite": summary["all_states_finite"],
        "phase_range_valid": summary["phase_range_valid"],
        "restart_exact_for_all_cases": summary["restart_exact_for_all_cases"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, case_ids, hashes = training_data()
    if hashes != protocol["training_data_sha256"] or len(case_ids) != protocol["case_count"]:
        raise ValueError("Training snapshot changed")
    source = ROOT / protocol["source"]
    paths = _paths(source)
    include_growth_ratio = int(protocol.get("summary_schema_version", 1)) >= 2
    if protocol.get("source_code_sha256") and sha(Path(__file__)) != protocol["source_code_sha256"]:
        raise ValueError("Long-horizon audit source code changed")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        replay = [{"seed": seed, "checkpoint_sha256": sha(path), **_member_report(HierarchicalStateOperator.load(path), arrays, protocol["cycles"], include_growth_ratio=include_growth_ratio)} for seed, path in paths.items()]
    if replay != summary["reports"]:
        raise ValueError("Composite long-horizon replay mismatch")
    return {
        "status": "verified_hro_composite_long_horizon_audit",
        "seed_count": len(replay),
        "cycles": protocol["cycles"],
        "all_states_finite": summary["all_states_finite"],
        "phase_range_valid": summary["phase_range_valid"],
        "restart_exact_for_all_cases": summary["restart_exact_for_all_cases"],
        "fresh_solver_calls": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

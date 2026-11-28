"""Profile terminal hidden-state growth for the composite HRO checkpoint.

The earlier twelve-cycle audit reported a cumulative stage-average memory
statistic.  This read-only companion reports the memory and state at the end
of every cycle, where the terminal point is the stage-4 transition.  It uses
the same existing checkpoints and historical cases and makes no training or
physical-solver calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audit_hro_composite_long_horizon import _continue_from_cycle
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.evaluation.hro_restart_runtime import HRORestartPayload
from SciML.models.v12.learning_historical_rollout import BLOCKS
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_SOURCE = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_composite_terminal_profile_20261127_r4"
SEEDS = (20261121, 20261122, 20261123)
CYCLES = 12
SPLIT_CYCLE = 6


def _member_report(model: HierarchicalStateOperator, arrays: dict[str, object], cycles: int) -> dict[str, object]:
    states = []
    memories = []
    restart_differences = []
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
            state, memory = payload.to_tensors(dtype=initial.dtype)
            resumed_states, resumed_memories = _continue_from_cycle(
                model, state, memory, control, SPLIT_CYCLE, cycles,
            )
            restart_differences.append({
                "state": float((resumed_states - direct["states"][:, SPLIT_CYCLE * 5 - 1:]).abs().max()),
                "memory": float((resumed_memories - direct["memories"][:, SPLIT_CYCLE * 5 - 1:]).abs().max()),
            })
            states.append(direct["states"])
            memories.append(direct["memories"])

    state_array = torch.cat(states, dim=0).cpu().numpy()
    memory_array = torch.cat(memories, dim=0).cpu().numpy()
    phase = state_array[..., BLOCKS["xi"]]
    per_cycle: dict[str, object] = {}
    terminal_memory_values = []
    for cycle in range(1, cycles + 1):
        # The operator stores four states in the first cycle and five in each
        # later cycle because later cycles begin with an explicit stage-5
        # transition.  Keep the offset explicit instead of assuming 5×cycle.
        start, terminal_index = _cycle_bounds(cycle)
        terminal_state = state_array[:, terminal_index]
        terminal_memory = memory_array[:, terminal_index]
        cycle_memory = memory_array[:, start:terminal_index + 1]
        terminal_memory_l2 = np.linalg.norm(terminal_memory, axis=-1)
        terminal_memory_mean_l2 = float(terminal_memory_l2.mean())
        terminal_memory_values.append(terminal_memory_mean_l2)
        per_cycle[str(cycle)] = {
            "terminal_sma_state_rms_K": float(np.sqrt(np.mean(np.square(terminal_state[..., BLOCKS["sma_K"]])))),
            "terminal_htf4_state_rms_K": float(np.sqrt(np.mean(np.square(terminal_state[..., BLOCKS["htf4_K"]])))),
            "terminal_memory_mean_l2": terminal_memory_mean_l2,
            "cycle_memory_mean_l2": float(np.linalg.norm(cycle_memory, axis=-1).mean()),
        }

    terminal_memory_values = np.asarray(terminal_memory_values, dtype=np.float64)
    cycle_numbers = np.arange(1, cycles + 1, dtype=np.float64)
    terminal_differences = np.diff(terminal_memory_values)
    return {
        "finite_states": bool(np.isfinite(state_array).all()),
        "finite_memories": bool(np.isfinite(memory_array).all()),
        "phase_min": float(phase.min()),
        "phase_max": float(phase.max()),
        "per_cycle": per_cycle,
        "terminal_memory_values": terminal_memory_values.tolist(),
        "terminal_memory_differences": terminal_differences.tolist(),
        "terminal_memory_growth_ratio": float(terminal_memory_values[-1] / terminal_memory_values[0] - 1.0),
        "terminal_memory_slope_per_cycle": float(np.polyfit(cycle_numbers, terminal_memory_values, 1)[0]),
        "terminal_memory_monotone_non_decreasing": bool(np.all(terminal_differences >= -1e-12)),
        "restart_state_max_abs_difference": max(item["state"] for item in restart_differences),
        "restart_memory_max_abs_difference": max(item["memory"] for item in restart_differences),
        "restart_exact_for_all_cases": all(
            item["state"] == 0.0 and item["memory"] == 0.0 for item in restart_differences
        ),
    }


def _paths(source: Path) -> dict[int, Path]:
    return {seed: source / f"s{seed}/model.pt" for seed in SEEDS}


def _cycle_bounds(cycle: int) -> tuple[int, int]:
    """Return the first and terminal-state indices for one stored cycle."""
    if cycle < 1:
        raise ValueError("cycle numbers start at one")
    start = 0 if cycle == 1 else 4 + 5 * (cycle - 2)
    terminal = 3 if cycle == 1 else start + 4
    return start, terminal


def _build_report(source: Path, output: Path) -> dict[str, object]:
    arrays, case_ids, hashes = training_data()
    paths = _paths(source)
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("Composite candidate checkpoint bundle is incomplete")
    protocol = {
        "status": "written_before_terminal_memory_profile",
        "source": source.relative_to(ROOT).as_posix(),
        "seeds": list(SEEDS),
        "cycles": CYCLES,
        "split_cycle": SPLIT_CYCLE,
        "case_count": len(case_ids),
        "training_data_sha256": hashes,
        "checkpoint_sha256": {str(seed): sha(path) for seed, path in paths.items()},
        "source_code_sha256": sha(Path(__file__)),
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
                **_member_report(HierarchicalStateOperator.load(path), arrays, CYCLES),
            })

    cycle_summary = {}
    for cycle in range(1, CYCLES + 1):
        cycle_summary[str(cycle)] = {
            key: {
                "mean": float(np.mean([row["per_cycle"][str(cycle)][key] for row in reports])),
                "sd": float(np.std([row["per_cycle"][str(cycle)][key] for row in reports], ddof=1)),
                "values": [row["per_cycle"][str(cycle)][key] for row in reports],
            }
            for key in (
                "terminal_sma_state_rms_K",
                "terminal_htf4_state_rms_K",
                "terminal_memory_mean_l2",
                "cycle_memory_mean_l2",
            )
        }
    report = {
        "status": "completed_hro_terminal_memory_profile_audit",
        "model_only": True,
        "accuracy_claim": False,
        "reports": reports,
        "cycle_summary": cycle_summary,
        "terminal_memory_growth_ratio": {
            "mean": float(np.mean([row["terminal_memory_growth_ratio"] for row in reports])),
            "sd": float(np.std([row["terminal_memory_growth_ratio"] for row in reports], ddof=1)),
            "values": [row["terminal_memory_growth_ratio"] for row in reports],
            "interpretation": "Terminal stage-4 hidden-state growth from cycle 1 to cycle 12. This is a model-only stability signal without a physical-accuracy threshold.",
        },
        "terminal_memory_slope_per_cycle": {
            "mean": float(np.mean([row["terminal_memory_slope_per_cycle"] for row in reports])),
            "sd": float(np.std([row["terminal_memory_slope_per_cycle"] for row in reports], ddof=1)),
            "values": [row["terminal_memory_slope_per_cycle"] for row in reports],
        },
        "all_states_finite": all(row["finite_states"] for row in reports),
        "all_memories_finite": all(row["finite_memories"] for row in reports),
        "phase_range_valid": all(0.0 <= row["phase_min"] and row["phase_max"] <= 1.0 for row in reports),
        "terminal_memory_monotone_non_decreasing": all(row["terminal_memory_monotone_non_decreasing"] for row in reports),
        "restart_exact_for_all_cases": all(row["restart_exact_for_all_cases"] for row in reports),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "interpretation": "Terminal-memory profiling corrects the cumulative-average ambiguity in the earlier long-horizon diagnostic. It does not establish long-horizon physical accuracy, hidden-storage ownership or unseen-cycle generalization.",
    }
    write(output / "summary.json", report)
    write(output / "manifest.json", {
        "sha256": {
            "protocol.json": sha(output / "protocol.json"),
            "summary.json": sha(output / "summary.json"),
        }
    })
    return report


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new terminal-memory profile directory")
    output.mkdir(parents=True)
    report = _build_report(source, output)
    return {
        "status": report["status"],
        "seed_count": len(report["reports"]),
        "cycles": CYCLES,
        "terminal_memory_growth_ratio": report["terminal_memory_growth_ratio"],
        "all_states_finite": report["all_states_finite"],
        "phase_range_valid": report["phase_range_valid"],
        "restart_exact_for_all_cases": report["restart_exact_for_all_cases"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.get("sha256", {}).items():
        if sha(output / name) != expected:
            raise ValueError(f"Terminal profile manifest mismatch: {name}")
    if sha(Path(__file__)) != protocol["source_code_sha256"]:
        raise ValueError("Terminal profile source code changed")
    arrays, case_ids, hashes = training_data()
    if hashes != protocol["training_data_sha256"] or len(case_ids) != protocol["case_count"]:
        raise ValueError("Training snapshot changed")
    source = ROOT / protocol["source"]
    paths = _paths(source)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        replay = [
            {
                "seed": seed,
                "checkpoint_sha256": sha(path),
                **_member_report(HierarchicalStateOperator.load(path), arrays, protocol["cycles"]),
            }
            for seed, path in paths.items()
        ]
    if replay != summary["reports"]:
        raise ValueError("Terminal profile replay mismatch")
    if summary["fresh_training_calls"] != 0 or summary["fresh_solver_calls"] != 0:
        raise ValueError("Terminal profile must be model-only")
    return {
        "status": "verified_hro_terminal_memory_profile_audit",
        "seed_count": len(replay),
        "cycles": protocol["cycles"],
        "terminal_memory_growth_ratio": summary["terminal_memory_growth_ratio"],
        "all_states_finite": summary["all_states_finite"],
        "phase_range_valid": summary["phase_range_valid"],
        "restart_exact_for_all_cases": summary["restart_exact_for_all_cases"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

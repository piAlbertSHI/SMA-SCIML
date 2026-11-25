"""Audit six-cycle model-only stability across the saved HRO ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.learning_historical_rollout import BLOCKS
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_ensemble_long_horizon_20261126_r2"
SEEDS = (20261121, 20261122, 20261123)
CANDIDATE = "fluid_separated_balanced"
CYCLES = 6


def _paths(source: Path) -> list[Path]:
    return [source / CANDIDATE / f"s{seed}" / "model.pt" for seed in SEEDS]


def _member_report(model: HierarchicalStateOperator, arrays: dict[str, torch.Tensor], cycles: int = CYCLES) -> dict[str, object]:
    with torch.no_grad():
        result = model(arrays["initial"], arrays["control"], cycles)
    states = result["states"].cpu().numpy()
    memories = result["memories"].cpu().numpy()
    phase = states[..., BLOCKS["xi"]]
    per_cycle = {}
    for cycle in range(1, cycles + 1):
        cycle_states = states[:, : (cycle * 5), :]
        per_cycle[str(cycle)] = {
            "sma_state_rms_K": float(np.sqrt(np.mean(np.square(cycle_states[..., BLOCKS["sma_K"]])))),
            "htf4_state_rms_K": float(np.sqrt(np.mean(np.square(cycle_states[..., BLOCKS["htf4_K"]])))),
            "memory_mean_l2": float(np.linalg.norm(memories[:, : (cycle * 5), :], axis=-1).mean()),
        }
    return {
        "finite_states": bool(np.isfinite(states).all()),
        "finite_memories": bool(np.isfinite(memories).all()),
        "phase_min": float(phase.min()),
        "phase_max": float(phase.max()),
        "final_memory_mean_l2": float(np.linalg.norm(result["final_memory"].cpu().numpy(), axis=-1).mean()),
        "per_cycle": per_cycle,
    }


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT, cycles: int = CYCLES) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if cycles < 1:
        raise ValueError("cycles must be positive")
    if output.exists():
        raise FileExistsError("use a new HRO ensemble long-horizon audit directory")
    arrays, case_ids, hashes = training_data()
    paths = _paths(source)
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("HRO ensemble checkpoint is incomplete")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_ensemble_long_horizon_audit",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate": CANDIDATE,
        "seeds": list(SEEDS),
        "cycles": cycles,
        "case_count": len(case_ids),
        "training_data_sha256": hashes,
        "checkpoint_sha256": {str(seed): sha(path) for seed, path in zip(SEEDS, paths)},
        "model_only": True,
        "accuracy_claim": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    reports = []
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for seed, path in zip(SEEDS, paths):
            reports.append({"seed": seed, "checkpoint_sha256": sha(path), **_member_report(HierarchicalStateOperator.load(path), arrays, cycles)})
    cycle_summary = {}
    for cycle in range(1, cycles + 1):
        values = {key: [row["per_cycle"][str(cycle)][key] for row in reports] for key in ("sma_state_rms_K", "htf4_state_rms_K", "memory_mean_l2")}
        cycle_summary[str(cycle)] = {
            key: {"mean": float(np.mean(value)), "sd": float(np.std(value, ddof=1)), "values": value}
            for key, value in values.items()
        }
    summary = {
        "status": "completed_hro_ensemble_long_horizon_audit",
        "model_only": True,
        "accuracy_claim": False,
        "reports": reports,
        "cycle_summary": cycle_summary,
        "all_states_finite": all(row["finite_states"] for row in reports),
        "all_memories_finite": all(row["finite_memories"] for row in reports),
        "phase_range_valid": all(0.0 <= row["phase_min"] and row["phase_max"] <= 1.0 for row in reports),
        "interpretation": f"The three saved HRO members remain finite and phase-bounded through {cycles} model-only cycles. The cycle-wise spread is a seed-stability diagnostic, not a long-horizon accuracy or unseen-cycle generalization claim.",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "seed_count": len(SEEDS),
        "case_count": len(case_ids),
        "cycles": cycles,
        "all_states_finite": summary["all_states_finite"],
        "phase_range_valid": summary["phase_range_valid"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, case_ids, hashes = training_data()
    if hashes != protocol["training_data_sha256"] or len(case_ids) != protocol["case_count"]:
        raise ValueError("Training snapshot changed")
    paths = [ROOT / protocol["source"] / protocol["candidate"] / f"s{seed}" / "model.pt" for seed in protocol["seeds"]]
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        replay = [{"seed": seed, "checkpoint_sha256": sha(path), **_member_report(HierarchicalStateOperator.load(path), arrays, protocol["cycles"])} for seed, path in zip(protocol["seeds"], paths)]
    if replay != summary["reports"]:
        raise ValueError("Long-horizon ensemble replay mismatch")
    return {
        "status": "verified_hro_ensemble_long_horizon_audit",
        "seed_count": len(replay),
        "cycles": protocol["cycles"],
        "all_states_finite": summary["all_states_finite"],
        "phase_range_valid": summary["phase_range_valid"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cycles", type=int, default=CYCLES)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output, args.cycles)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

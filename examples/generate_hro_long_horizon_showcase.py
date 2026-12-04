"""Generate a 30/100-cycle HRO model-only projection showcase.

The historical HRO checkpoints are rolled forward without training, solver calls,
or future observations.  The output is an execution/stability visualization only:
the physical archive has labels through cycle 3, so cycles 4--100 are not an
accuracy benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import BLOCKS, HierarchicalStateOperator


DEFAULT_SOURCE = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_model_only_horizon_showcase_20261203_r1"
DEFAULT_ASSETS = ROOT / "assets/hro_long_horizon"
SEEDS = (20261121, 20261122, 20261123)
TARGET_CYCLES = (1, 3, 12, 30, 100)


def _checkpoint_paths(source: Path) -> dict[int, Path]:
    return {seed: source / f"s{seed}" / "model.pt" for seed in SEEDS}


def _metrics(state: torch.Tensor, memory: torch.Tensor) -> dict[str, float]:
    state_np = state.detach().cpu().numpy()
    memory_np = memory.detach().cpu().numpy()
    sma = state_np[:, BLOCKS["sma_K"]]
    htf4 = state_np[:, BLOCKS["htf4_K"]]
    phase = state_np[:, BLOCKS["xi"]]
    return {
        "sma_mean_K": float(sma.mean()),
        "sma_min_K": float(sma.min()),
        "sma_max_K": float(sma.max()),
        "htf4_mean_K": float(htf4.mean()),
        "htf4_min_K": float(htf4.min()),
        "htf4_max_K": float(htf4.max()),
        "phase_mean": float(phase.mean()),
        "phase_min": float(phase.min()),
        "phase_max": float(phase.max()),
        "memory_mean_l2": float(np.linalg.norm(memory_np, axis=-1).mean()),
    }


def _rollout_case(
    model: HierarchicalStateOperator,
    initial: torch.Tensor,
    control: torch.Tensor,
    cycles: int,
    capture_cycles: set[int],
) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
    state = initial
    memory = None
    rows: list[dict[str, float]] = []
    fields: dict[str, np.ndarray] = {}
    times = torch.linspace(0.0, 1.0, 51, dtype=state.dtype, device=state.device)
    positions = torch.linspace(0.0, 1.0, 101, dtype=state.dtype, device=state.device)
    with torch.no_grad():
        for cycle in range(1, cycles + 1):
            stages = ([5] if cycle > 1 else []) + [1, 2, 3, 4]
            for stage in stages:
                decode = stage == 4 and cycle in capture_cycles
                out = model.step(
                    state,
                    control,
                    stage,
                    memory,
                    times=times if decode else None,
                    positions=positions if decode else None,
                )
                state, memory = out["state"], out["memory"]
                if decode:
                    fields[str(cycle)] = out["field"][0].detach().cpu().numpy()
            rows.append({"cycle": cycle, **_metrics(state, memory)})
    return rows, fields


def _aggregate(seed_rows: dict[int, list[list[dict[str, float]]]], cycles: int) -> dict[str, dict[str, object]]:
    metric_names = [
        "sma_mean_K", "sma_min_K", "sma_max_K", "htf4_mean_K", "htf4_min_K", "htf4_max_K",
        "phase_mean", "phase_min", "phase_max", "memory_mean_l2",
    ]
    result: dict[str, dict[str, object]] = {}
    for cycle in range(1, cycles + 1):
        by_seed: dict[str, float] = {}
        for metric in metric_names:
            seed_values = []
            for seed in SEEDS:
                case_rows = seed_rows[seed]
                values = [rows[cycle - 1][metric] for rows in case_rows]
                seed_values.append(float(np.mean(values)))
            by_seed[metric] = {
                "mean": float(np.mean(seed_values)),
                "sd": float(np.std(seed_values, ddof=1)),
                "values": seed_values,
            }
        result[str(cycle)] = by_seed
    return result


def _plot_projection(cycle_summary: dict[str, dict[str, object]], output: Path) -> None:
    cycles = np.arange(1, len(cycle_summary) + 1)
    metrics = {
        "sma_mean_K": ("Mean SMA state temperature (K)", "#b2182b"),
        "htf4_mean_K": ("Mean HTF state temperature (K)", "#2166ac"),
        "memory_mean_l2": ("Mean recurrent-memory norm", "#4d9221"),
        "phase_mean": ("Mean phase fraction", "#762a83"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), constrained_layout=True)
    for ax, (metric, (title, color)) in zip(axes.flat, metrics.items()):
        mean = np.array([cycle_summary[str(c)][metric]["mean"] for c in cycles])
        sd = np.array([cycle_summary[str(c)][metric]["sd"] for c in cycles])
        ax.plot(cycles, mean, color=color, lw=2.2, label="three-seed mean")
        ax.fill_between(cycles, mean - sd, mean + sd, color=color, alpha=0.16, label="seed SD")
        for mark in TARGET_CYCLES:
            if mark <= cycles[-1]:
                ax.axvline(mark, color="#555555", lw=0.8, ls="--", alpha=0.6)
                ax.text(mark, 0.98, f"c{mark}", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Cycle")
        ax.grid(alpha=0.22)
        ax.legend(loc="best", frameon=False, fontsize=8)
    axes[0, 0].set_ylabel("K")
    axes[0, 1].set_ylabel("K")
    axes[1, 0].set_ylabel("L2")
    axes[1, 1].set_ylabel("fraction")
    fig.suptitle("HRO model-only long-horizon projection", fontsize=15)
    fig.savefig(output.with_suffix(".png"), dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def _plot_field_atlas(fields: dict[str, np.ndarray], output: Path) -> None:
    cycles = [c for c in TARGET_CYCLES if str(c) in fields]
    fig, axes = plt.subplots(2, len(cycles), figsize=(3.1 * len(cycles), 6.0), squeeze=False, constrained_layout=True)
    labels = ["SMA field", "HTF field"]
    for col, cycle in enumerate(cycles):
        field = fields[str(cycle)]
        for row in range(2):
            ax = axes[row, col]
            im = ax.imshow(field[row], origin="lower", aspect="auto", extent=(0, 1, 0, 1), cmap="magma")
            ax.set_title(f"{labels[row]} · cycle {cycle}", fontsize=9)
            ax.set_xlabel("normalized radius")
            if col == 0:
                ax.set_ylabel("normalized local time")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="K")
    fig.suptitle("Stage-4 field snapshots from one HRO case", fontsize=14)
    fig.savefig(output.with_suffix(".png"), dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT, assets: Path = DEFAULT_ASSETS, cycles: int = 100) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    assets = Path(assets).resolve()
    if cycles < max(TARGET_CYCLES):
        raise ValueError(f"cycles must be at least {max(TARGET_CYCLES)}")
    if output.exists():
        raise FileExistsError("use a new HRO long-horizon showcase directory")
    arrays, case_ids, data_hashes = training_data()
    checkpoints = _checkpoint_paths(source)
    if not all(path.is_file() for path in checkpoints.values()):
        raise FileNotFoundError("HRO checkpoint bundle is incomplete")
    output.mkdir(parents=True)
    assets.mkdir(parents=True, exist_ok=True)
    protocol = {
        "status": "written_before_hro_long_horizon_showcase",
        "source": source.relative_to(ROOT).as_posix(),
        "seeds": list(SEEDS),
        "case_ids": list(case_ids),
        "cycles": cycles,
        "target_cycles": list(TARGET_CYCLES),
        "training_data_sha256": data_hashes,
        "checkpoint_sha256": {str(seed): sha(path) for seed, path in checkpoints.items()},
        "source_code_sha256": sha(Path(__file__)),
        "model_only": True,
        "accuracy_claim": False,
        "physical_labels_through_cycle": 3,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }
    write(output / "protocol.json", protocol)
    seed_rows: dict[int, list[list[dict[str, float]]]] = {}
    selected_fields: dict[str, np.ndarray] | None = None
    selected_case_index = 0
    selected_case_id = str(case_ids[selected_case_index])
    reports = []
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for seed, path in checkpoints.items():
            model = HierarchicalStateOperator.load(path)
            case_rows: list[list[dict[str, float]]] = []
            member_fields: dict[str, np.ndarray] = {}
            for index in range(len(case_ids)):
                rows, fields = _rollout_case(
                    model,
                    arrays["initial"][index:index + 1],
                    arrays["control"][index:index + 1],
                    cycles,
                    set(TARGET_CYCLES) if index == selected_case_index else set(),
                )
                case_rows.append(rows)
                if index == selected_case_index:
                    member_fields = fields
            seed_rows[seed] = case_rows
            reports.append({
                "seed": seed,
                "checkpoint_sha256": sha(path),
                "case_count": len(case_ids),
                "finite": all(np.isfinite(row[metric]) for rows in case_rows for row in rows for metric in row if metric != "cycle"),
                "phase_min": float(min(row["phase_min"] for rows in case_rows for row in rows)),
                "phase_max": float(max(row["phase_max"] for rows in case_rows for row in rows)),
                "cycle_30": case_rows[selected_case_index][29],
                "cycle_100": case_rows[selected_case_index][99],
            })
            if seed == SEEDS[0]:
                selected_fields = member_fields
    assert selected_fields is not None
    cycle_summary = _aggregate(seed_rows, cycles)
    field_npz = output / "selected_case_stage4_fields.npz"
    np.savez_compressed(field_npz, **{f"cycle_{key}": value for key, value in selected_fields.items()})
    _plot_projection(cycle_summary, output / "hro_long_horizon_projection")
    _plot_field_atlas(selected_fields, output / "hro_long_horizon_field_atlas")
    for name in ("hro_long_horizon_projection.png", "hro_long_horizon_projection.svg", "hro_long_horizon_field_atlas.png", "hro_long_horizon_field_atlas.svg"):
        (assets / name).write_bytes((output / name).read_bytes())
    summary = {
        "status": "completed_hro_long_horizon_showcase",
        "model_only": True,
        "accuracy_claim": False,
        "physical_labels_through_cycle": 3,
        "selected_case_id": selected_case_id,
        "reports": reports,
        "cycle_summary": cycle_summary,
        "target_cycle_rows": {str(c): cycle_summary[str(c)] for c in TARGET_CYCLES},
        "all_members_finite": all(row["finite"] for row in reports),
        "phase_range_valid": all(0.0 <= row["phase_min"] and row["phase_max"] <= 1.0 for row in reports),
        "interpretation": "Thirty- and one-hundred-cycle trajectories are model-only HRO projections from the existing checkpoints. They demonstrate execution behavior and recurrent-memory evolution; they are not physical-accuracy validation because the archived physical labels stop at cycle 3.",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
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
        "target_cycles": list(TARGET_CYCLES),
        "all_members_finite": summary["all_members_finite"],
        "phase_range_valid": summary["phase_range_valid"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"artifact hash mismatch: {relative}")
    if sha(Path(__file__)) != protocol["source_code_sha256"]:
        raise ValueError("showcase source code changed")
    arrays, case_ids, data_hashes = training_data()
    if list(case_ids) != protocol["case_ids"] or data_hashes != protocol["training_data_sha256"]:
        raise ValueError("training snapshot changed")
    checkpoints = _checkpoint_paths(ROOT / protocol["source"])
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        replay_reports = []
        replay_seed_rows: dict[int, list[list[dict[str, float]]]] = {}
        for seed, path in checkpoints.items():
            model = HierarchicalStateOperator.load(path)
            rows_for_seed = []
            selected_fields = {}
            for index in range(len(case_ids)):
                rows, fields = _rollout_case(model, arrays["initial"][index:index + 1], arrays["control"][index:index + 1], protocol["cycles"], set(protocol["target_cycles"]) if index == 0 else set())
                rows_for_seed.append(rows)
                if index == 0:
                    selected_fields = fields
            replay_seed_rows[seed] = rows_for_seed
            replay_reports.append({
                "seed": seed,
                "checkpoint_sha256": sha(path),
                "case_count": len(case_ids),
                "finite": all(np.isfinite(row[metric]) for rows in rows_for_seed for row in rows for metric in row if metric != "cycle"),
                "phase_min": float(min(row["phase_min"] for rows in rows_for_seed for row in rows)),
                "phase_max": float(max(row["phase_max"] for rows in rows_for_seed for row in rows)),
                "cycle_30": rows_for_seed[0][29],
                "cycle_100": rows_for_seed[0][99],
            })
    if replay_reports != summary["reports"]:
        raise ValueError("long-horizon report replay mismatch")
    if _aggregate(replay_seed_rows, protocol["cycles"]) != summary["cycle_summary"]:
        raise ValueError("long-horizon cycle summary replay mismatch")
    return {
        "status": "verified_hro_long_horizon_showcase",
        "seed_count": len(protocol["seeds"]),
        "case_count": len(case_ids),
        "cycles": protocol["cycles"],
        "target_cycles": protocol["target_cycles"],
        "all_members_finite": summary["all_members_finite"],
        "phase_range_valid": summary["phase_range_valid"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output, args.assets, args.cycles)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

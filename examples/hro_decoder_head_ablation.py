"""Screen a channel-separated HRO field decoder on the existing 6/2 split.

The experiment changes decoder capacity only. It keeps the protected-state
loss, data snapshot, validation cases and fixed update budget explicit. No
physical solver is called and no sealed test cohort is used for selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .hro_internal_validation import (
    FIT_CASE_IDS,
    VALIDATION_CASE_IDS,
    _aggregate,
    _case_subset,
    _score,
)
from .hro_spatial_ablation import _train_one
from .hro_temporal_profile_ablation import _aggregate_temporal, _gate, _temporal_score
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT = ROOT / "evidence/experiments/hro_decoder_head_ablation_20261124"
UPDATES = 80
BATCH_CASES = 2
LR = 0.0003
SEEDS = (20261121,)

BASE = {
    "spatial_points": 51,
    "gradient_weight": 0.01,
    "curvature_weight": 0.0,
    "curvature_channel_weights": None,
    "field_channel_weights": [1.0, 1.5],
    "curvature_start_fraction": 1.0,
    "spatial_jitter_fraction": 0.5,
    "entry_time_weight": 0.5,
    "entry_field_weight": 0.75,
    "state_block_weights": [1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 2.5, 1.25],
    "state_stage_weights": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.25, 1.5, 1.75],
    "late_time_weight": 0.0,
    "late_time_channel_weights": None,
}

CANDIDATES = {
    "protected_state_control": {
        **copy.deepcopy(BASE),
        "decoder_channel_heads": False,
    },
    "channel_separated_balanced": {
        **copy.deepcopy(BASE),
        "decoder_channel_heads": True,
    },
    "channel_separated_htf_late": {
        **copy.deepcopy(BASE),
        "decoder_channel_heads": True,
        "late_time_weight": 0.10,
        "late_time_channel_weights": [0.0, 1.0],
    },
    "fluid_separated_balanced": {
        **copy.deepcopy(BASE),
        "decoder_fluid_head": True,
    },
    "fluid_separated_htf_late": {
        **copy.deepcopy(BASE),
        "decoder_fluid_head": True,
        "late_time_weight": 0.10,
        "late_time_channel_weights": [0.0, 1.0],
    },
    "fluid_residual_balanced": {
        **copy.deepcopy(BASE),
        "decoder_fluid_residual_head": True,
        "decoder_fluid_residual_scale": 0.25,
    },
    "fluid_residual_htf_late": {
        **copy.deepcopy(BASE),
        "decoder_fluid_residual_head": True,
        "decoder_fluid_residual_scale": 0.25,
        "late_time_weight": 0.10,
        "late_time_channel_weights": [0.0, 1.0],
    },
    "fluid_separated_htf_entry": {
        **copy.deepcopy(BASE),
        "decoder_fluid_head": True,
        "entry_time_weight": 1.0,
        "entry_time_channel_weights": [0.0, 1.0],
    },
    "fluid_separated_htf_entry_light": {
        **copy.deepcopy(BASE),
        "decoder_fluid_head": True,
        "entry_time_weight": 0.25,
        "entry_time_channel_weights": [0.0, 1.0],
    },
    "fluid_stage_heads_balanced": {
        **copy.deepcopy(BASE),
        "decoder_fluid_stage_heads": True,
    },
    "fluid_stage_residual_balanced": {
        **copy.deepcopy(BASE),
        "decoder_fluid_stage_residual_head": True,
        "decoder_fluid_residual_scale": 0.25,
    },
}


def run(
    output: Path = DEFAULT,
    updates: int = UPDATES,
    batch_cases: int = BATCH_CASES,
    lr: float = LR,
    seeds: tuple[int, ...] = SEEDS,
    candidate_settings: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("Use a new decoder-head experiment directory")
    if updates < 1 or not 1 <= batch_cases <= len(FIT_CASE_IDS) or lr <= 0:
        raise ValueError("Invalid fixed training budget")
    if not seeds:
        raise ValueError("At least one seed is required")

    arrays, all_ids, hashes = training_data()
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    candidate_settings = CANDIDATES if candidate_settings is None else candidate_settings
    if "protected_state_control" not in candidate_settings:
        raise ValueError("The control candidate is required for gate evaluation")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_fitting",
        "experiment": "hro_decoder_head_ablation_20261124",
        "seeds": list(seeds),
        "updates_per_seed": updates,
        "batch_cases": batch_cases,
        "learning_rate": lr,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "candidates": candidate_settings,
        "data_sha256": hashes,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "source_sha256": {
            "examples/hro_decoder_head_ablation.py": sha(Path(__file__)),
            "examples/hro_spatial_ablation.py": sha(ROOT / "examples/hro_spatial_ablation.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "environment": {
            "python": platform.python_version(),
        },
    }
    write(output / "protocol.json", protocol)

    rows = {candidate: [] for candidate in candidate_settings}
    fit_seconds: dict[str, float] = {}
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for candidate, settings in candidate_settings.items():
            for seed in seeds:
                destination = output / candidate / f"s{seed}"
                fit = _train_one(
                    destination,
                    fit_arrays,
                    list(FIT_CASE_IDS),
                    hashes,
                    candidate,
                    seed,
                    updates,
                    batch_cases,
                    lr,
                    settings_override=settings,
                )
                model = HierarchicalStateOperator.load(destination / "model.pt")
                validation = {
                    "base": _score(model, validation_arrays, VALIDATION_CASE_IDS),
                    "temporal": _temporal_score(model, validation_arrays, VALIDATION_CASE_IDS),
                }
                write(destination / "validation.json", validation)
                rows[candidate].append(validation)
                fit_seconds[f"{candidate}/s{seed}"] = float(fit["training_seconds"])

    aggregate = _aggregate_temporal(rows, seeds)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_decoder_head_screening",
        "fresh_solver_calls": 0,
        "fresh_training_calls": len(candidate_settings) * len(seeds),
        "sealed_test_cases_opened": False,
        "aggregate": aggregate,
        "gates": gates,
        "fit_seconds_by_run": fit_seconds,
        "total_fit_seconds": float(sum(fit_seconds.values())),
        "total_seconds": float(time.perf_counter() - started),
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "selected_candidate": gates["selected_candidate"],
        "total_fit_seconds": summary["total_fit_seconds"],
        "total_seconds": summary["total_seconds"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT) -> dict[str, object]:
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot checksum changed")
    validation_arrays = _case_subset(arrays, all_ids, protocol["validation_case_ids"])
    rows = {candidate: [] for candidate in protocol["candidates"]}
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            for seed in protocol["seeds"]:
                destination = output / candidate / f"s{seed}"
                model = HierarchicalStateOperator.load(destination / "model.pt")
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = {
                    "base": _score(model, validation_arrays, protocol["validation_case_ids"]),
                    "temporal": _temporal_score(model, validation_arrays, protocol["validation_case_ids"]),
                }
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                rows[candidate].append(replay)
                training_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
                if training_protocol["training_case_ids"] != protocol["fit_case_ids"]:
                    raise ValueError(f"Training split mismatch: {candidate}/s{seed}")
                if training_protocol["updates"] != protocol["updates_per_seed"]:
                    raise ValueError(f"Update budget mismatch: {candidate}/s{seed}")
                history = json.loads((destination / "history.json").read_text(encoding="utf-8"))
                if len(history) != protocol["updates_per_seed"]:
                    raise ValueError(f"History length mismatch: {candidate}/s{seed}")
    aggregate = _aggregate_temporal(rows, protocol["seeds"])
    if aggregate != summary["aggregate"]:
        raise ValueError("Aggregate replay mismatch")
    if _gate(aggregate) != summary["gates"]:
        raise ValueError("Gate replay mismatch")
    return {
        "status": "verified_hro_decoder_head_screening",
        "checkpoint_replays": len(protocol["candidates"]) * len(protocol["seeds"]),
        "scores_recomputed": True,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--batch-cases", type=int, default=BATCH_CASES)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--candidates", default=",".join(CANDIDATES))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    candidate_names = tuple(value.strip() for value in args.candidates.split(",") if value.strip())
    if any(name not in CANDIDATES for name in candidate_names):
        parser.error(f"Unknown candidate in {candidate_names}")
    candidate_settings = {name: CANDIDATES[name] for name in candidate_names}
    result = (
        verify(args.output)
        if args.verify_only
        else run(args.output, args.updates, args.batch_cases, args.lr, seeds, candidate_settings)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

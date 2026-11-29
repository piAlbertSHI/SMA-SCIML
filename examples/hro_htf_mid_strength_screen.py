"""Run a matched mid-time HTF continuation at a stronger projection strength.

The established mid-time screen used strength 0.02.  This companion screen
reuses its source checkpoints, optimizer state, sampling sequence and gates,
and tests strength 0.05 against a same-budget continuation control.  It is an
internal dose-response study.  No historical test cohort or physical solver
is used for selection.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import hro_htf_mid_matched_screen as base
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset, _aggregate
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_mid_strength_005_20261128_r1"
CANDIDATES = {
    "matched_continuation_control": 0.0,
    "matched_mid_htf_projection_005": 0.05,
}
PROTECTED_AUXILIARY_OBJECTIVES = ()
BATCH_SAMPLING = "random"


def _protocol(source_protocol: dict, hashes: dict, candidates: dict,
              protected_auxiliary_objectives: tuple[dict, ...],
              experiment_name: str, runner_path: Path | None = None,
              batch_sampling: str = BATCH_SAMPLING,
              auxiliary_parameter_modules=None) -> dict:
    runner_path = Path(runner_path or Path(__file__)).resolve()
    return {
        "status": "written_before_matched_continuation",
        "experiment": experiment_name,
        "source_run": base.SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_candidate": base.SOURCE_CANDIDATE,
        "candidates": candidates,
        "auxiliary_objectives": list(base.AUXILIARY_OBJECTIVES),
        "protected_field_objectives": [dict(objective) for objective in protected_auxiliary_objectives],
        "auxiliary_parameter_modules": (
            list(auxiliary_parameter_modules)
            if auxiliary_parameter_modules is not None else None
        ),
        "matched_control": {
            "same_source_checkpoint_per_seed": True,
            "same_saved_optimizer_state_per_seed": True,
            "same_saved_numpy_and_torch_rng_state_per_seed": True,
            "control_auxiliary_strength": 0.0,
        },
        "matched_sampling_sequence": {
            "required_keys": ["train_case_ids", "time_indices", "position_indices"],
            "exact_per_seed_equality": True,
        },
        "protected_objectives": (
            ["base_joint", "entry_field"]
            + [f"protected_field_{index}" for index in range(len(protected_auxiliary_objectives))]
        ),
        "seeds": list(base.SEEDS),
        "appended_updates_per_branch": base.UPDATES,
        "batch_cases": base.BATCH_CASES,
        "batch_sampling": batch_sampling,
        "learning_rate": base.CONTINUATION_LR,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "data_sha256": hashes,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "selection_reference": "matched_continuation_control_per_seed",
        "selection_gates": {
            "state_block_regression_fraction_mean_max": 0.05,
            "state_block_regression_fraction_each_seed_max": 0.05,
            "per_material_entry_sma_and_htf_each_seed_non_regression": True,
            "mid_htf_all_and_outer_each_material_each_seed_non_regression": True,
            "recA_and_recAS_future_field_each_seed_non_regression": True,
            "early_outer_htf_each_material_and_all_each_seed_non_regression": True,
            "exact_checkpoint_replay": True,
        },
        "source_code_sha256": {
            runner_path.relative_to(ROOT).as_posix(): sha(runner_path),
            "examples/hro_htf_mid_strength_screen.py": sha(Path(__file__)),
            "examples/hro_htf_mid_matched_screen.py": sha(ROOT / "examples/hro_htf_mid_matched_screen.py"),
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "source_protocol_sha256": sha(base.SOURCE_ROOT / "protocol.json"),
        "source_checkpoint_sha256": {
            str(seed): {
                "model": sha(base._source_paths_checked(seed)[0]),
                "training_state": sha(base._source_paths_checked(seed)[1]),
            }
            for seed in base.SEEDS
        },
        "source_budget_settings": source_protocol["source_control_settings"],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "interpretation_limit": (
            "This screen compares matched existing-data continuations on the internal split. "
            "It does not promote a checkpoint or establish unseen-material, third-cycle, "
            "independent-grid, experimental, FE, or energy-closure validity."
        ),
    }


def _assert_matched_branch_provenance(
    root: Path, seed: int, candidate_name: str = "matched_mid_htf_projection_005",
) -> None:
    control = root / "matched_continuation_control" / f"s{seed}"
    candidate = root / candidate_name / f"s{seed}"
    control_protocol = json.loads((control / "protocol.json").read_text(encoding="utf-8"))
    candidate_protocol = json.loads((candidate / "protocol.json").read_text(encoding="utf-8"))
    for key in (
        "source_checkpoint_sha256",
        "source_training_state_sha256",
        "appended_updates",
        "batch_cases",
        "learning_rate",
    ):
        if control_protocol.get(key) != candidate_protocol.get(key):
            raise ValueError(f"Matched branch provenance mismatch for seed {seed}: {key}")
    control_history = json.loads((control / "history.json").read_text(encoding="utf-8"))
    candidate_history = json.loads((candidate / "history.json").read_text(encoding="utf-8"))
    if len(control_history) != base.UPDATES or len(candidate_history) != base.UPDATES:
        raise ValueError(f"Matched history update count mismatch for seed {seed}")
    for control_step, candidate_step in zip(control_history, candidate_history):
        for key in ("train_case_ids", "time_indices", "position_indices"):
            if control_step.get(key) != candidate_step.get(key):
                raise ValueError(f"Matched sampling mismatch for seed {seed}, key {key}")


def run(
    output: Path = DEFAULT_OUTPUT,
    candidates: dict | None = None,
    protected_auxiliary_objectives: tuple[dict, ...] = PROTECTED_AUXILIARY_OBJECTIVES,
    experiment_name: str = "hro_htf_mid_strength_005_20261128_r1",
    runner_path: Path | None = None,
    batch_sampling: str = BATCH_SAMPLING,
    auxiliary_parameter_modules=None,
) -> dict:
    output = Path(output).resolve()
    candidates = dict(CANDIDATES if candidates is None else candidates)
    protected_auxiliary_objectives = tuple(protected_auxiliary_objectives)
    if output.exists():
        raise FileExistsError("Use a new mid-strength screen directory")
    source_protocol = base._source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    write(output / "protocol.json", _protocol(
        source_protocol, hashes, candidates, protected_auxiliary_objectives,
        experiment_name, runner_path=runner_path, batch_sampling=batch_sampling,
        auxiliary_parameter_modules=auxiliary_parameter_modules,
    ))
    branch_rows = {}
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, strength in candidates.items():
            branch_rows[candidate] = []
            for seed in base.SEEDS:
                source_model, source_state = base._source_paths_checked(seed)
                destination = output / candidate / f"s{seed}"
                branch_summaries[f"{candidate}/s{seed}"] = base._run_branch(
                    destination, candidate, strength, seed, arrays, all_ids, hashes,
                    source_protocol["source_control_settings"], source_model, source_state,
                    protect_entry=True,
                    auxiliary_channel=1,
                    auxiliary_objectives=base.AUXILIARY_OBJECTIVES,
                    source_protocol_path=base.SOURCE_ROOT / "protocol.json",
                    auxiliary_history_key="mid_htf_auxiliary",
                    protected_auxiliary_objectives=protected_auxiliary_objectives,
                    batch_sampling=batch_sampling,
                    auxiliary_parameter_modules=auxiliary_parameter_modules,
                )
                validation = base._validation(
                    destination / "model.pt", arrays, validation_arrays,
                    list(VALIDATION_CASE_IDS),
                )
                write(destination / "validation.json", validation)
                branch_rows[candidate].append(validation)
        candidate_name = next(
            name for name in candidates if name != "matched_continuation_control"
        )
        for seed in base.SEEDS:
            _assert_matched_branch_provenance(output, seed, candidate_name)
        for branch_summary in branch_summaries.values():
            branch_summary["matched_sampling_sequence_verified"] = True
    aggregate = base._aggregate_screen(branch_rows)
    gates = base._gate(aggregate)
    summary = {
        "status": "completed_hro_htf_mid_strength_screening",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "aggregate": aggregate,
        "gates": gates,
        "branch_summaries": branch_summaries,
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
        "total_seconds": summary["total_seconds"],
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    torch.set_num_threads(1)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot checksum changed")
    validation_arrays = _case_subset(arrays, all_ids, protocol["validation_case_ids"])
    branch_rows = {}
    replay_count = 0
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            branch_rows[candidate] = []
            for seed in protocol["seeds"]:
                destination = output / candidate / f"s{seed}"
                model = base.HierarchicalStateOperator.load(destination / "model.pt")
                base._verify_execution(destination, model)
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = base._validation(
                    destination / "model.pt", arrays, validation_arrays,
                    protocol["validation_case_ids"],
                )
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                branch_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
                if branch_protocol.get("protected_objectives") != protocol.get("protected_objectives"):
                    raise ValueError(f"Missing protected objectives: {candidate}/s{seed}")
                if branch_protocol.get("batch_sampling", "random") != protocol.get("batch_sampling", "random"):
                    raise ValueError(f"Batch sampling mismatch: {candidate}/s{seed}")
                if branch_protocol.get("auxiliary_parameter_modules") != protocol.get("auxiliary_parameter_modules"):
                    raise ValueError(f"Auxiliary parameter module mismatch: {candidate}/s{seed}")
                branch_rows[candidate].append(saved)
                replay_count += 1
        candidate_name = next(
            name for name in protocol["candidates"] if name != "matched_continuation_control"
        )
        for seed in protocol["seeds"]:
            _assert_matched_branch_provenance(output, int(seed), candidate_name)
    aggregate = base._aggregate_screen(branch_rows)
    gates = base._gate(aggregate)
    if aggregate != summary["aggregate"] or gates != summary["gates"]:
        raise ValueError("Mid-strength aggregate or gate mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Mid-strength screen cannot promote a candidate")
    return {
        "status": "verified_hro_htf_mid_strength_screening",
        "checkpoint_replays": replay_count,
        "scores_recomputed": True,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "selected_candidate": gates["selected_candidate"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

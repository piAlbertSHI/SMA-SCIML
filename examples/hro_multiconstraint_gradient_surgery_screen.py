"""Screen multi-constraint late-SMA gradient surgery.

The preceding single-constraint screen improved recAS late SMA but failed the
strict entry-field gate.  This follow-up keeps the same archived control
continuation as its reference and protects both the joint objective and the
time-zero entry-field objective while projecting the late-SMA auxiliary
gradient.  It contains six new branches (two strengths, three seeds), uses no
new physical simulations, and never opens the sealed test cases.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .hro_gradient_surgery_screen import (
    BATCH_CASES,
    CANDIDATES as SINGLE_CONSTRAINT_CANDIDATES,
    DEFAULT_OUTPUT as SINGLE_CONSTRAINT_OUTPUT,
    SEEDS,
    SOURCE_RUN,
    UPDATES,
    _aggregate_results,
    _branch_validation,
    _case_subset,
    _gate,
    _load_source_protocol,
    _run_branch,
    _source_paths,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_multiconstraint_gradient_surgery_screen_20261127_r1"
BASELINE_OUTPUT = SINGLE_CONSTRAINT_OUTPUT.parent / "hro_gradient_surgery_screen_20261127_r2"
CANDIDATES = {
    "multi_constraint_projection_005": 0.05,
    "multi_constraint_projection_010": 0.10,
}


def _baseline_rows() -> dict[str, list[dict]]:
    if not BASELINE_OUTPUT.exists():
        raise FileNotFoundError(f"Missing single-constraint baseline: {BASELINE_OUTPUT}")
    summary = json.loads((BASELINE_OUTPUT / "summary.json").read_text(encoding="utf-8"))
    if summary.get("candidate_promoted") or summary.get("gates", {}).get("selected_candidate"):
        raise ValueError("Baseline must remain an unpromoted failed screen")
    rows = []
    for seed in SEEDS:
        path = BASELINE_OUTPUT / "continuation_control" / f"s{seed}" / "validation.json"
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return {"continuation_control": rows}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new multi-constraint experiment directory")
    source_protocol = _load_source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    baseline_rows = _baseline_rows()
    settings = source_protocol["candidates"]["protected_state_control"]
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_continuation",
        "experiment": "hro_multiconstraint_gradient_surgery_screen_20261127_r1",
        "candidates": CANDIDATES,
        "seeds": list(SEEDS),
        "appended_updates_per_branch": UPDATES,
        "batch_cases": BATCH_CASES,
        "learning_rate": 3e-5,
        "protected_objectives": ["base_joint", "entry_field"],
        "source_run": SOURCE_RUN.relative_to(ROOT).as_posix(),
        "baseline_screen": BASELINE_OUTPUT.relative_to(ROOT).as_posix(),
        "baseline_screen_summary_sha256": sha(BASELINE_OUTPUT / "summary.json"),
        "source_control_settings": settings,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "data_sha256": hashes,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "selection_gates": {
            "state_block_regression_fraction_max": 0.05,
            "entry_sma_and_htf_non_regression": True,
            "recA_and_recAS_future_field_non_regression": True,
            "recAS_late_sma_mean_improves_or_preserved": True,
            "recAS_late_sma_three_seed_non_regression": True,
            "exact_checkpoint_replay": True,
        },
        "source_code_sha256": {
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "examples/hro_multiconstraint_gradient_surgery_screen.py": sha(ROOT / "examples/hro_multiconstraint_gradient_surgery_screen.py"),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "source_run_protocol_sha256": sha(SOURCE_RUN / "protocol.json"),
        "source_run_summary_sha256": sha(SOURCE_RUN / "summary.json"),
        "source_checkpoint_sha256": {
            str(seed): {
                "model": sha(_source_paths(seed)[0]),
                "training_state": sha(_source_paths(seed)[1]),
            }
            for seed in SEEDS
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "interpretation_limit": (
            "A selected candidate remains a screened continuation and is not a "
            "default-model promotion."
        ),
    }
    write(output / "protocol.json", protocol)
    rows = dict(baseline_rows)
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, strength in CANDIDATES.items():
            for seed in SEEDS:
                source_model, source_state = _source_paths(seed)
                destination = output / candidate / f"s{seed}"
                branch_summaries[f"{candidate}/s{seed}"] = _run_branch(
                    destination, candidate, strength, seed, arrays, all_ids, hashes,
                    settings, source_model, source_state, protect_entry=True,
                )
                validation = _branch_validation(
                    destination / "model.pt", arrays,
                    _case_subset(arrays, all_ids, VALIDATION_CASE_IDS),
                    list(VALIDATION_CASE_IDS),
                )
                write(destination / "validation.json", validation)
                rows.setdefault(candidate, []).append(validation)
    aggregate = _aggregate_results(rows, SEEDS)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_multiconstraint_gradient_surgery_screening",
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "aggregate": aggregate,
        "gates": gates,
        "branch_summaries": branch_summaries,
        "baseline_screen": BASELINE_OUTPUT.relative_to(ROOT).as_posix(),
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
    torch.set_num_threads(1)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot checksum changed")
    rows = _baseline_rows()
    validation_arrays = _case_subset(arrays, all_ids, protocol["validation_case_ids"])
    replay_count = 0
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            for seed in protocol["seeds"]:
                destination = output / candidate / f"s{seed}"
                model = HierarchicalStateOperator.load(destination / "model.pt")
                from .hro_gradient_surgery_screen import _verify_execution
                _verify_execution(destination, model)
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = _branch_validation(
                    destination / "model.pt", arrays, validation_arrays,
                    protocol["validation_case_ids"],
                )
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                branch_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
                if branch_protocol.get("protected_objectives") != ["base_joint", "entry_field"]:
                    raise ValueError(f"Missing multi-constraint protection: {candidate}/s{seed}")
                rows.setdefault(candidate, []).append(saved)
                replay_count += 1
    aggregate = _aggregate_results(rows, tuple(protocol["seeds"]))
    gates = _gate(aggregate)
    if aggregate != summary["aggregate"]:
        raise ValueError("Aggregate validation mismatch")
    if gates != summary["gates"]:
        raise ValueError("Gate validation mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Screening result must not promote a default checkpoint")
    return {
        "status": "verified_hro_multiconstraint_gradient_surgery_screening",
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

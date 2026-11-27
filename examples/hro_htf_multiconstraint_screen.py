"""Screen a protected late-HTF auxiliary objective after SMA selection.

The candidate is compared with the ordinary continuation from the same
archived checkpoints.  Both the base joint objective and the time-zero entry
field objective are protected; only the recAS late HTF field objective changes.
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
    SEEDS,
    SOURCE_RUN,
    UPDATES,
    _branch_validation,
    _case_subset,
    _load_source_protocol,
    _run_branch,
    _source_paths,
    _verify_execution,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _aggregate
from .hro_multiconstraint_gradient_surgery_screen import BASELINE_OUTPUT
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_multiconstraint_screen_20261127_r1"
CANDIDATES = {
    "htf_multi_constraint_projection_005": 0.05,
    "htf_multi_constraint_projection_010": 0.10,
}


def _baseline_rows(arrays: dict, all_ids: list[str], validation_arrays: dict) -> dict[str, list[dict]]:
    rows = []
    for seed in SEEDS:
        path = BASELINE_OUTPUT / "continuation_control" / f"s{seed}" / "model.pt"
        rows.append(_branch_validation(path, arrays, validation_arrays,
                                       list(VALIDATION_CASE_IDS), auxiliary_channel=1))
    return {"ordinary_continuation": rows}


def _aggregate_htf(rows: dict[str, list[dict]]) -> dict:
    aggregate = _aggregate(
        {candidate: [row["base"] for row in candidate_rows]
         for candidate, candidate_rows in rows.items()},
        SEEDS,
    )
    for candidate, candidate_rows in rows.items():
        values = [row["recAS_late_htf_K"] for row in candidate_rows]
        aggregate[candidate]["recAS_late_htf_K"] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
            "seeds": list(SEEDS),
            "values": values,
        }
    return aggregate


def _gate_htf(aggregate: dict) -> dict:
    reference = aggregate["ordinary_continuation"]
    gates = {}
    for candidate, metrics in aggregate.items():
        state_ratios = {
            key: metrics["state"][key]["mean"] / reference["state"][key]["mean"] - 1.0
            for key in metrics["state"]
        }
        entry_safe = all(
            metrics["field"][key]["mean"] <= reference["field"][key]["mean"]
            for key in ("sma_entry_K", "htf_entry_K")
        )
        material_safe = all(
            metrics["per_material"][material]["combined_future_K"]["mean"]
            <= reference["per_material"][material]["combined_future_K"]["mean"]
            for material in ("recA", "recAS")
        )
        late_improved = (
            metrics["recAS_late_htf_K"]["mean"]
            <= reference["recAS_late_htf_K"]["mean"]
        )
        late_seed_safe = all(
            candidate_value <= reference_value
            for candidate_value, reference_value in zip(
                metrics["recAS_late_htf_K"]["values"],
                reference["recAS_late_htf_K"]["values"],
            )
        )
        gates[candidate] = {
            "state_safe": bool(max(state_ratios.values()) <= 0.05),
            "entry_safe": bool(entry_safe),
            "material_field_safe": bool(material_safe),
            "recAS_late_htf_improved_or_preserved": bool(late_improved),
            "three_seed_recAS_late_htf_non_regression": bool(late_seed_safe),
            "max_state_regression_fraction": float(max(state_ratios.values())),
            "recAS_late_htf_change_fraction": float(
                metrics["recAS_late_htf_K"]["mean"] /
                reference["recAS_late_htf_K"]["mean"] - 1.0
            ),
            "passed": bool(
                candidate != "ordinary_continuation"
                and max(state_ratios.values()) <= 0.05
                and entry_safe and material_safe and late_improved and late_seed_safe
            ),
        }
    passed = [candidate for candidate, gate in gates.items() if gate["passed"]]
    selected = min(passed, key=lambda name: aggregate[name]["recAS_late_htf_K"]["mean"]) if passed else None
    return {"candidates": gates, "selected_candidate": selected}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new HTF experiment directory")
    source_protocol = _load_source_protocol()
    arrays, all_ids, hashes = training_data()
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    # The ordinary-continuation baseline is part of the aggregate gate.  Lock
    # the reduction path before scoring it so the later replay uses the same
    # floating-point execution contract.
    torch.set_num_threads(1)
    rows = _baseline_rows(arrays, all_ids, validation_arrays)
    settings = source_protocol["candidates"]["protected_state_control"]
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_continuation",
        "experiment": "hro_htf_multiconstraint_screen_20261127_r1",
        "candidates": CANDIDATES,
        "seeds": list(SEEDS),
        "appended_updates_per_branch": UPDATES,
        "batch_cases": BATCH_CASES,
        "learning_rate": 3e-5,
        "protected_objectives": ["base_joint", "entry_field"],
        "auxiliary_objective": "recAS late HTF field error from time fraction 0.5",
        "source_run": SOURCE_RUN.relative_to(ROOT).as_posix(),
        "baseline_screen": BASELINE_OUTPUT.relative_to(ROOT).as_posix(),
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "data_sha256": hashes,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "source_code_sha256": {
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "examples/hro_htf_multiconstraint_screen.py": sha(ROOT / "examples/hro_htf_multiconstraint_screen.py"),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
        },
        "source_checkpoint_sha256": {
            str(seed): {"model": sha(_source_paths(seed)[0]), "training_state": sha(_source_paths(seed)[1])}
            for seed in SEEDS
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    write(output / "protocol.json", protocol)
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
                    settings, source_model, source_state,
                    protect_entry=True, auxiliary_channel=1,
                )
                validation = _branch_validation(
                    destination / "model.pt", arrays, validation_arrays,
                    list(VALIDATION_CASE_IDS), auxiliary_channel=1,
                )
                write(destination / "validation.json", validation)
                rows.setdefault(candidate, []).append(validation)
    aggregate = _aggregate_htf(rows)
    gates = _gate_htf(aggregate)
    summary = {
        "status": "completed_hro_htf_multiconstraint_screening",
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
    return {"status": summary["status"], "selected_candidate": gates["selected_candidate"],
            "total_seconds": summary["total_seconds"], "fresh_solver_calls": 0,
            "sealed_test_cases_opened": False}


def repair_summary(output: Path = DEFAULT_OUTPUT) -> dict:
    """Rebuild only the aggregate from saved checkpoints under the replay contract.

    This repair is for the first screen run, whose baseline aggregate was
    computed before the single-thread contract was applied. It never trains or
    changes model checkpoints.
    """
    output = Path(output)
    summary_path = output / "summary.json"
    protocol_path = output / "protocol.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    old_summary_sha = sha(summary_path)
    arrays, all_ids, hashes = training_data()
    if hashes != protocol["data_sha256"]:
        raise ValueError("Training snapshot checksum changed")
    validation_arrays = _case_subset(arrays, all_ids, protocol["validation_case_ids"])
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        rows = _baseline_rows(arrays, all_ids, validation_arrays)
        for candidate in protocol["candidates"]:
            if candidate == "ordinary_continuation":
                continue
            rows[candidate] = []
            for seed in protocol["seeds"]:
                destination = output / candidate / f"s{seed}"
                rows[candidate].append(json.loads(
                    (destination / "validation.json").read_text(encoding="utf-8")
                ))
        aggregate = _aggregate_htf(rows)
        gates = _gate_htf(aggregate)
    if summary["fresh_solver_calls"] != 0 or summary["sealed_test_cases_opened"]:
        raise ValueError("Cannot repair a run with solver calls or sealed-test access")
    summary["aggregate"] = aggregate
    summary["gates"] = gates
    summary["verification_repair"] = {
        "reason": "baseline aggregate was first computed before single-thread replay lock",
        "old_summary_sha256": old_summary_sha,
        "single_threaded": True,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    repair = {
        "status": "repaired_htf_screen_aggregate_determinism",
        "summary_sha256_before": old_summary_sha,
        "summary_sha256_after": sha(summary_path),
        "reason": summary["verification_repair"]["reason"],
        "single_threaded": True,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }
    write(output / "verification_repair.json", repair)
    return repair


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
    validation_arrays = _case_subset(arrays, all_ids, protocol["validation_case_ids"])
    rows = _baseline_rows(arrays, all_ids, validation_arrays)
    replay_count = 0
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            for seed in protocol["seeds"]:
                destination = output / candidate / f"s{seed}"
                model = HierarchicalStateOperator.load(destination / "model.pt")
                _verify_execution(destination, model)
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = _branch_validation(destination / "model.pt", arrays, validation_arrays,
                                            protocol["validation_case_ids"], auxiliary_channel=1)
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                branch_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
                if branch_protocol.get("auxiliary_field_channel") != 1:
                    raise ValueError(f"HTF auxiliary channel missing: {candidate}/s{seed}")
                rows.setdefault(candidate, []).append(saved)
                replay_count += 1
    aggregate = _aggregate_htf(rows)
    gates = _gate_htf(aggregate)
    if aggregate != summary["aggregate"] or gates != summary["gates"]:
        raise ValueError("HTF aggregate or gate mismatch")
    return {"status": "verified_hro_htf_multiconstraint_screening", "checkpoint_replays": replay_count,
            "scores_recomputed": True, "fresh_solver_calls": 0, "sealed_test_cases_opened": False,
            "selected_candidate": gates["selected_candidate"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--repair-summary", action="store_true")
    args = parser.parse_args()
    if args.repair_summary:
        result = repair_summary(args.output)
    else:
        result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

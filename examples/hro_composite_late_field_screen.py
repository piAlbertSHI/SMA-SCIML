"""Screen a protected late-HTF plus terminal-SMA auxiliary objective.

The screen starts every branch from the same archived protected-state control
checkpoint. The auxiliary objective combines recAS HTF error after time 0.5
with recAS SMA error after time 0.9. The joint loss and entry-field loss are
protected by the active-set projection. This is a candidate screen only.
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
    _score,
    _source_paths,
    _verify_execution,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _aggregate, _predict, _rmse
from .hro_multiconstraint_gradient_surgery_screen import BASELINE_OUTPUT
from .hro_temporal_profile_ablation import _temporal_score
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
CANDIDATES = {
    "composite_projection_005": 0.05,
    "composite_projection_010": 0.10,
}
AUXILIARY_OBJECTIVES = (
    {"channel": 1, "start_fraction": 0.5, "weight": 1.0},
    {"channel": 0, "start_fraction": 0.9, "weight": 0.5},
)


def _terminal_sma_score(model, arrays, case_ids) -> float:
    prediction = _predict(model, arrays, case_ids)
    truth = arrays["fields"].numpy()
    use = np.asarray(["_recas_" in case_id.lower() for case_id in case_ids])
    times = np.linspace(0.0, 1.0, truth.shape[3])
    late = times >= 0.9
    return _rmse(
        prediction["fields"][use][:, :, 0][:, :, late, :],
        truth[use][:, :, 0][:, :, late, :],
    )


def _validation(model_path: Path, arrays: dict, validation_arrays: dict,
                validation_ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    result = _branch_validation(
        model_path, arrays, validation_arrays, validation_ids, auxiliary_channel=1,
    )
    result["recAS_terminal_sma_K"] = _terminal_sma_score(model, validation_arrays, validation_ids)
    return result


def _baseline_rows(arrays: dict, validation_arrays: dict) -> dict[str, list[dict]]:
    rows = []
    for seed in SEEDS:
        path = BASELINE_OUTPUT / "continuation_control" / f"s{seed}" / "model.pt"
        rows.append(_validation(path, arrays, validation_arrays, list(VALIDATION_CASE_IDS)))
    return {"ordinary_continuation": rows}


def _aggregate_composite(rows: dict[str, list[dict]]) -> dict:
    aggregate = _aggregate(
        {candidate: [row["base"] for row in candidate_rows]
         for candidate, candidate_rows in rows.items()},
        SEEDS,
    )
    for candidate, candidate_rows in rows.items():
        aggregate[candidate]["temporal"] = {}
        for key in candidate_rows[0]["temporal"]:
            values = [row["temporal"][key] for row in candidate_rows]
            aggregate[candidate]["temporal"][key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "seeds": list(SEEDS),
                "values": values,
            }
        for key in ("recAS_late_sma_K", "recAS_late_htf_K", "recAS_terminal_sma_K"):
            values = [row[key] for row in candidate_rows]
            aggregate[candidate][key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "seeds": list(SEEDS),
                "values": values,
            }
    return aggregate


def _gate(aggregate: dict) -> dict:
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
        seed_checks = {}
        for key in ("recAS_late_sma_K", "recAS_late_htf_K", "recAS_terminal_sma_K"):
            seed_checks[key] = all(
                candidate_value <= reference_value
                for candidate_value, reference_value in zip(
                    metrics[key]["values"], reference[key]["values"]
                )
            )
        gates[candidate] = {
            "state_safe": bool(max(state_ratios.values()) <= 0.05),
            "entry_safe": bool(entry_safe),
            "material_field_safe": bool(material_safe),
            "recAS_late_sma_improved_or_preserved": bool(
                metrics["recAS_late_sma_K"]["mean"] <= reference["recAS_late_sma_K"]["mean"]
            ),
            "recAS_late_htf_improved_or_preserved": bool(
                metrics["recAS_late_htf_K"]["mean"] <= reference["recAS_late_htf_K"]["mean"]
            ),
            "recAS_terminal_sma_improved_or_preserved": bool(
                metrics["recAS_terminal_sma_K"]["mean"] <= reference["recAS_terminal_sma_K"]["mean"]
            ),
            "three_seed_non_regression": seed_checks,
            "max_state_regression_fraction": float(max(state_ratios.values())),
            "late_sma_change_fraction": float(
                metrics["recAS_late_sma_K"]["mean"] / reference["recAS_late_sma_K"]["mean"] - 1.0
            ),
            "late_htf_change_fraction": float(
                metrics["recAS_late_htf_K"]["mean"] / reference["recAS_late_htf_K"]["mean"] - 1.0
            ),
            "terminal_sma_change_fraction": float(
                metrics["recAS_terminal_sma_K"]["mean"] /
                reference["recAS_terminal_sma_K"]["mean"] - 1.0
            ),
            "passed": bool(
                candidate != "ordinary_continuation"
                and max(state_ratios.values()) <= 0.05
                and entry_safe
                and material_safe
                and all(seed_checks.values())
                and metrics["recAS_late_sma_K"]["mean"] <= reference["recAS_late_sma_K"]["mean"]
                and metrics["recAS_late_htf_K"]["mean"] <= reference["recAS_late_htf_K"]["mean"]
                and metrics["recAS_terminal_sma_K"]["mean"] <= reference["recAS_terminal_sma_K"]["mean"]
            ),
        }
    passed = [candidate for candidate, gate in gates.items() if gate["passed"]]
    selected = min(passed, key=lambda name: aggregate[name]["recAS_terminal_sma_K"]["mean"]) if passed else None
    return {"candidates": gates, "selected_candidate": selected}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new composite late-field experiment directory")
    source_protocol = _load_source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    torch.set_num_threads(1)
    rows = _baseline_rows(arrays, validation_arrays)
    settings = source_protocol["candidates"]["protected_state_control"]
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_continuation",
        "experiment": "hro_composite_late_field_screen_20261127_r1",
        "candidates": CANDIDATES,
        "auxiliary_objectives": list(AUXILIARY_OBJECTIVES),
        "protected_objectives": ["base_joint", "entry_field"],
        "seeds": list(SEEDS),
        "appended_updates_per_branch": UPDATES,
        "batch_cases": BATCH_CASES,
        "learning_rate": 3e-5,
        "source_run": SOURCE_RUN.relative_to(ROOT).as_posix(),
        "baseline_screen": BASELINE_OUTPUT.relative_to(ROOT).as_posix(),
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
            "recAS_late_sma_non_regression": True,
            "recAS_late_htf_non_regression": True,
            "recAS_terminal_sma_non_regression": True,
            "three_seed_non_regression": True,
            "exact_checkpoint_replay": True,
        },
        "source_code_sha256": {
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "examples/hro_composite_late_field_screen.py": sha(ROOT / "examples/hro_composite_late_field_screen.py"),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
        },
        "source_run_protocol_sha256": sha(SOURCE_RUN / "protocol.json"),
        "source_run_summary_sha256": sha(SOURCE_RUN / "summary.json"),
        "source_checkpoint_sha256": {
            str(seed): {"model": sha(_source_paths(seed)[0]), "training_state": sha(_source_paths(seed)[1])}
            for seed in SEEDS
        },
        "source_control_settings": settings,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "interpretation_limit": "A selected candidate remains an internal continuation screen and is not a default-model promotion.",
    }
    write(output / "protocol.json", protocol)
    branch_summaries = {}
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for candidate, strength in CANDIDATES.items():
            for seed in SEEDS:
                source_model, source_state = _source_paths(seed)
                destination = output / candidate / f"s{seed}"
                branch_summaries[f"{candidate}/s{seed}"] = _run_branch(
                    destination, candidate, strength, seed, arrays, all_ids, hashes,
                    settings, source_model, source_state, protect_entry=True,
                    auxiliary_channel=0, auxiliary_objectives=AUXILIARY_OBJECTIVES,
                )
                validation = _validation(destination / "model.pt", arrays, validation_arrays, list(VALIDATION_CASE_IDS))
                write(destination / "validation.json", validation)
                rows.setdefault(candidate, []).append(validation)
    aggregate = _aggregate_composite(rows)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_composite_late_field_screening",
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
    rows = _baseline_rows(arrays, validation_arrays)
    replay_count = 0
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            for seed in protocol["seeds"]:
                destination = output / candidate / f"s{seed}"
                model = HierarchicalStateOperator.load(destination / "model.pt")
                _verify_execution(destination, model)
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = _validation(destination / "model.pt", arrays, validation_arrays, protocol["validation_case_ids"])
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                branch_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
                if branch_protocol.get("protected_objectives") != ["base_joint", "entry_field"]:
                    raise ValueError(f"Missing composite protection: {candidate}/s{seed}")
                if branch_protocol.get("auxiliary_field_channels") != [1, 0]:
                    raise ValueError(f"Composite field channels missing: {candidate}/s{seed}")
                rows.setdefault(candidate, []).append(saved)
                replay_count += 1
    aggregate = _aggregate_composite(rows)
    gates = _gate(aggregate)
    if aggregate != summary["aggregate"]:
        raise ValueError("Aggregate validation mismatch")
    if gates != summary["gates"]:
        raise ValueError("Gate validation mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Screening result must not promote a default checkpoint")
    return {"status": "verified_hro_composite_late_field_screening", "checkpoint_replays": replay_count,
            "scores_recomputed": True, "fresh_solver_calls": 0, "sealed_test_cases_opened": False,
            "selected_candidate": gates["selected_candidate"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

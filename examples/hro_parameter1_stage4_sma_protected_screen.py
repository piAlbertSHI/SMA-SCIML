"""Screen a protected Parameter 1 late-SMA continuation.

The historical test localization identified a recA stage-4 late-SMA
regression in the composite continuation, concentrated away from the center.
This screen uses the supervised ``c2s4`` late-SMA proxy, material-stratified
batches, and gradient projection against the joint, entry and Parameter 2
late-SMA objectives. Report-facing labels use Parameter 1 (recA) and
Parameter 2 (recAS); internal case keys remain unchanged for traceability.
It reuses saved checkpoints and optimizer states; no solver call or new
physical trajectory is involved.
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
    CONTINUATION_LR,
    SEEDS,
    UPDATES,
    _branch_validation,
    _case_subset,
    _material,
    _run_branch,
    _verify_execution,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _aggregate, _predict, _rmse
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


SOURCE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
SOURCE_CANDIDATE = "composite_projection_010"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_parameter1_stage4_sma_protected_20261130_r1"
DISPLAY_PARAMETER_LABELS = {
    "recA": "Parameter 1",
    "recAS": "Parameter 2",
}
CANDIDATES = {
    "matched_continuation_control": 0.0,
    "parameter_1_c2s4_late_sma_projection_002": 0.02,
    "parameter_1_c2s4_late_sma_projection_005": 0.05,
}
AUXILIARY_OBJECTIVES = (
    {
        "material": "recA",
        "channel": 0,
        "field_keys": ["c2s4"],
        "start_fraction": 0.60,
        "end_fraction": 1.0,
        "position_window": [1.0 / 3.0, 1.0],
        "weight": 1.0,
    },
)
PROTECTED_AUXILIARY_OBJECTIVES = (
    {
        "material": "recA",
        "channel": 0,
        "field_keys": ["c1s2", "c1s4", "c2s2", "c2s4"],
        "start_fraction": 0.60,
        "end_fraction": 1.0,
        "weight": 1.0,
    },
    {
        "material": "recA",
        "channel": 1,
        "field_keys": ["c1s2", "c1s4", "c2s2", "c2s4"],
        "start_fraction": 0.60,
        "end_fraction": 1.0,
        "weight": 1.0,
    },
    {
        "material": "recAS",
        "channel": 0,
        "field_keys": ["c1s2", "c1s4", "c2s2", "c2s4"],
        "start_fraction": 0.60,
        "end_fraction": 1.0,
        "weight": 1.0,
    },
    {
        "material": "recAS",
        "channel": 1,
        "field_keys": ["c1s2", "c1s4", "c2s2", "c2s4"],
        "start_fraction": 0.60,
        "end_fraction": 1.0,
        "weight": 1.0,
    },
)


def _source_paths(seed: int) -> tuple[Path, Path]:
    branch = SOURCE_ROOT / SOURCE_CANDIDATE / f"s{seed}"
    model = branch / "model.pt"
    state = branch / "training_state.pt"
    if not model.exists() or not state.exists():
        raise FileNotFoundError(f"Missing source checkpoint for seed {seed}: {branch}")
    return model, state


def _late_c2s4_score(model: HierarchicalStateOperator, arrays: dict, case_ids: list[str], material: str, channel: int) -> float:
    prediction = _predict(model, arrays, case_ids)
    truth = arrays["fields"].numpy()
    use = np.asarray([_material(case_id) == material for case_id in case_ids])
    if not use.any():
        raise ValueError(f"No {material} case in validation split")
    times = np.linspace(0.0, 1.0, truth.shape[3])
    late = times >= 0.60
    return _rmse(
        prediction["fields"][use, 3, channel, late, :],
        truth[use, 3, channel, late, :],
    )


def _validation(model_path: Path, arrays: dict, validation_arrays: dict, validation_ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    result = _branch_validation(model_path, arrays, validation_arrays, validation_ids, auxiliary_channel=0)
    result["c2s4_late_sma_recA_K"] = _late_c2s4_score(model, validation_arrays, validation_ids, "recA", 0)
    result["c2s4_late_sma_recAS_K"] = _late_c2s4_score(model, validation_arrays, validation_ids, "recAS", 0)
    result["c2s4_late_htf_recA_K"] = _late_c2s4_score(model, validation_arrays, validation_ids, "recA", 1)
    result["c2s4_late_htf_recAS_K"] = _late_c2s4_score(model, validation_arrays, validation_ids, "recAS", 1)
    return result


def _aggregate_results(rows: dict[str, list[dict]]) -> dict:
    aggregate = _aggregate(
        {candidate: [row["base"] for row in candidate_rows]
         for candidate, candidate_rows in rows.items()},
        SEEDS,
    )
    for candidate, candidate_rows in rows.items():
        aggregate[candidate]["late_proxy"] = {}
        for key in (
            "c2s4_late_sma_recA_K",
            "c2s4_late_sma_recAS_K",
            "c2s4_late_htf_recA_K",
            "c2s4_late_htf_recAS_K",
        ):
            values = [row[key] for row in candidate_rows]
            aggregate[candidate]["late_proxy"][key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "seeds": list(SEEDS),
                "values": [float(value) for value in values],
            }
    return aggregate


def _seedwise_safe(candidate: dict, reference: dict) -> bool:
    return all(float(c) <= float(r) for c, r in zip(candidate["values"], reference["values"]))


def _gate(aggregate: dict) -> dict:
    reference = aggregate["matched_continuation_control"]
    gates = {}
    for candidate, metrics in aggregate.items():
        state_ratios = {
            key: metrics["state"][key]["mean"] / reference["state"][key]["mean"] - 1.0
            for key in metrics["state"]
        }
        state_seed_safe = all(
            all(c <= r * 1.05 for c, r in zip(metrics["state"][key]["values"], reference["state"][key]["values"]))
            for key in metrics["state"]
        )
        entry_safe = all(
            _seedwise_safe(metrics["field"][key], reference["field"][key])
            for key in ("sma_entry_K", "htf_entry_K")
        )
        material_safe = all(
            _seedwise_safe(metrics["per_material"][material]["combined_future_K"], reference["per_material"][material]["combined_future_K"])
            for material in ("recA", "recAS")
        )
        recA_safe = _seedwise_safe(metrics["late_proxy"]["c2s4_late_sma_recA_K"], reference["late_proxy"]["c2s4_late_sma_recA_K"])
        recAS_safe = _seedwise_safe(metrics["late_proxy"]["c2s4_late_sma_recAS_K"], reference["late_proxy"]["c2s4_late_sma_recAS_K"])
        gates[candidate] = {
            "state_safe_mean": bool(max(state_ratios.values()) <= 0.05),
            "state_safe_each_seed_within_5_percent": bool(state_seed_safe),
            "entry_safe_each_seed": bool(entry_safe),
            "material_future_safe_each_seed": bool(material_safe),
            "recA_late_sma_proxy_safe_each_seed": bool(recA_safe),
            "recAS_late_sma_protection_safe_each_seed": bool(recAS_safe),
            "max_state_regression_fraction_mean": float(max(state_ratios.values())),
            "recA_late_sma_proxy_change_fraction": float(
                metrics["late_proxy"]["c2s4_late_sma_recA_K"]["mean"] /
                reference["late_proxy"]["c2s4_late_sma_recA_K"]["mean"] - 1.0
            ),
            "passed": bool(
                candidate != "matched_continuation_control"
                and max(state_ratios.values()) <= 0.05
                and state_seed_safe
                and entry_safe
                and material_safe
                and recA_safe
                and recAS_safe
            ),
        }
    passed = [candidate for candidate, gate in gates.items() if gate["passed"]]
    selected = min(
        passed,
        key=lambda name: aggregate[name]["late_proxy"]["c2s4_late_sma_recA_K"]["mean"],
    ) if passed else None
    return {"candidates": gates, "selected_candidate": selected}


def _protocol(source_protocol: dict, hashes: dict) -> dict:
    return {
        "status": "written_before_material_balanced_continuation",
        "experiment": "hro_parameter1_stage4_sma_protected_20261130_r1",
        "source_run": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_candidate": SOURCE_CANDIDATE,
        "parameter_labels": DISPLAY_PARAMETER_LABELS,
        "labeling_rule": (
            "Use Parameter 1 and Parameter 2 in report-facing figures and prose; "
            "retain recA and recAS only in internal case keys and audit metadata."
        ),
        "candidates": CANDIDATES,
        "auxiliary_objectives": list(AUXILIARY_OBJECTIVES),
        "protected_field_objectives": list(PROTECTED_AUXILIARY_OBJECTIVES),
        "seeds": list(SEEDS),
        "appended_updates_per_branch": UPDATES,
        "batch_cases": BATCH_CASES,
        "batch_sampling": "material_stratified",
        "learning_rate": CONTINUATION_LR,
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
            "recA_and_recAS_future_field_each_seed_non_regression": True,
            "recA_c2s4_late_sma_proxy_each_seed_non_regression": True,
            "recAS_c2s4_late_sma_protection_each_seed_non_regression": True,
            "exact_checkpoint_replay": True,
        },
        "source_checkpoint_sha256": {
            str(seed): {
                "model": sha(_source_paths(seed)[0]),
                "training_state": sha(_source_paths(seed)[1]),
            }
            for seed in SEEDS
        },
        "source_protocol_sha256": sha(SOURCE_ROOT / "protocol.json"),
        "source_summary_sha256": sha(SOURCE_ROOT / "summary.json"),
        "source_control_settings": source_protocol["source_control_settings"],
        "source_code_sha256": {
            "examples/hro_recA_stage4_sma_late_screen.py": sha(Path(__file__)),
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "interpretation_limit": (
            "This is a matched existing-data continuation screen. It does not promote a checkpoint "
            "or establish unseen-material, independent-grid, experimental, FE, or energy-closure validity."
        ),
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new recA late-SMA screen directory")
    source_protocol = json.loads(
        (SOURCE_ROOT / "protocol.json").read_text(encoding="utf-8")
    )
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    write(output / "protocol.json", _protocol(source_protocol, hashes))
    rows = {candidate: [] for candidate in CANDIDATES}
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, strength in CANDIDATES.items():
            for seed in SEEDS:
                source_model, source_state = _source_paths(seed)
                destination = output / candidate / f"s{seed}"
                branch_summaries[f"{candidate}/s{seed}"] = _run_branch(
                    destination,
                    candidate,
                    strength,
                    seed,
                    arrays,
                    all_ids,
                    hashes,
                    source_protocol["source_control_settings"],
                    source_model,
                    source_state,
                    protect_entry=True,
                    auxiliary_channel=0,
                    auxiliary_objectives=AUXILIARY_OBJECTIVES,
                    source_protocol_path=SOURCE_ROOT / "protocol.json",
                    auxiliary_history_key="recA_c2s4_late_sma_auxiliary",
                    protected_auxiliary_objectives=PROTECTED_AUXILIARY_OBJECTIVES,
                    batch_sampling="material_stratified",
                )
                validation = _validation(destination / "model.pt", arrays, validation_arrays, list(VALIDATION_CASE_IDS))
                write(destination / "validation.json", validation)
                rows[candidate].append(validation)
        for branch_summary in branch_summaries.values():
            branch_summary["matched_sampling_sequence_verified"] = True
    aggregate = _aggregate_results(rows)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_parameter1_stage4_sma_protected_screen",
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
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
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
                _verify_execution(destination, model)
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = _validation(destination / "model.pt", arrays, validation_arrays, protocol["validation_case_ids"])
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                rows[candidate].append(saved)
    aggregate = _aggregate_results(rows)
    gates = _gate(aggregate)
    if aggregate != summary["aggregate"] or gates != summary["gates"]:
        raise ValueError("Aggregate or gate mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Continuation screen cannot promote a candidate")
    return {
        "status": "verified_hro_parameter1_stage4_sma_protected_screen",
        "checkpoint_replays": len(protocol["candidates"]) * len(protocol["seeds"]),
        "scores_recomputed": True,
        "fresh_training_calls": 0,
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

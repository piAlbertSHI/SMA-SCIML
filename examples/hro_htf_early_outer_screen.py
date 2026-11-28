"""Screen an early outer-radial HTF objective from the composite checkpoint.

This is a fixed six-branch continuation study.  Each branch starts from the
same saved ``composite_projection_010`` checkpoint for its seed and appends
120 updates.  The auxiliary objective is restricted to the ``c2s4`` training
field (the last supervised exchange field), HTF, normalized time
``1/49..0.20`` and radius ``0.80..1.00``.  The c2s4 objective is a training
proxy for the observed c3s4 entrance/early error; c3s4 is evaluated only in a
post-selection replay.  No physical solver call is made and no candidate is
promoted by this script.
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
    _aggregate_results,
    _branch_validation,
    _case_subset,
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
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_early_outer_screen_20261128_r1"
CANDIDATES = {
    "early_outer_htf_projection_005": 0.05,
    "early_outer_htf_projection_010": 0.10,
}
AUXILIARY_OBJECTIVES = (
    {
        "material": "all",
        "channel": 1,
        "field_keys": ["c2s4"],
        "start_fraction": 1.0 / 49.0,
        "end_fraction": 0.20,
        "position_window": [0.80, 1.00],
        "weight": 1.0,
    },
)


def _source_protocol() -> dict:
    protocol = json.loads((SOURCE_ROOT / "protocol.json").read_text(encoding="utf-8"))
    if SOURCE_CANDIDATE not in protocol.get("candidates", {}):
        raise ValueError("Composite source candidate is missing")
    settings = protocol.get("source_control_settings")
    if not isinstance(settings, dict):
        raise ValueError("Composite source control settings are missing")
    if tuple(protocol.get("seeds", ())) != SEEDS:
        raise ValueError("Composite source seed set changed")
    if int(protocol.get("appended_updates_per_branch", -1)) != UPDATES:
        raise ValueError("Composite source continuation budget changed")
    if protocol.get("candidate_promoted"):
        raise ValueError("Composite source must remain an internal checkpoint")
    return protocol


def _source_paths(seed: int) -> tuple[Path, Path]:
    branch = SOURCE_ROOT / SOURCE_CANDIDATE / f"s{seed}"
    return branch / "model.pt", branch / "training_state.pt"


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _early_outer_htf_score(model, arrays, case_ids) -> float:
    prediction = _predict(model, arrays, case_ids)
    truth = arrays["fields"].numpy()
    times = np.linspace(0.0, 1.0, truth.shape[3])
    positions = np.linspace(0.0, 1.0, truth.shape[4])
    selected_times = (times >= 1.0 / 49.0) & (times <= 0.20)
    selected_positions = (positions >= 0.80) & (positions <= 1.00)
    predicted = prediction["fields"][:, 3, 1][:, selected_times][:, :, selected_positions]
    observed = truth[:, 3, 1][:, selected_times][:, :, selected_positions]
    return _rmse(predicted, observed)


def _early_outer_htf_by_material(model, arrays, case_ids) -> dict[str, float]:
    result = {}
    for material in ("recA", "recAS"):
        use = np.asarray([_material(case_id) == material for case_id in case_ids])
        if not use.any():
            raise ValueError(f"No {material} case in validation split")
        result[material] = _early_outer_htf_score(
            model, {key: value[use] for key, value in arrays.items()},
            [case_id for case_id, keep in zip(case_ids, use) if keep],
        )
    return result


def _validation(model_path: Path, arrays: dict, validation_arrays: dict,
                validation_ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    result = _branch_validation(
        model_path, arrays, validation_arrays, validation_ids, auxiliary_channel=1,
    )
    result["early_outer_htf_K"] = _early_outer_htf_score(
        model, validation_arrays, validation_ids,
    )
    result["early_outer_htf_by_material_K"] = _early_outer_htf_by_material(
        model, validation_arrays, validation_ids,
    )
    return result


def _aggregate_screen(rows: dict[str, list[dict]]) -> dict:
    aggregate = _aggregate(
        {candidate: [row["base"] for row in candidate_rows]
         for candidate, candidate_rows in rows.items()},
        SEEDS,
    )
    for candidate, candidate_rows in rows.items():
        for key in ("recAS_late_htf_K", "early_outer_htf_K"):
            values = [row[key] for row in candidate_rows]
            aggregate[candidate][key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "seeds": list(SEEDS),
                "values": values,
            }
        aggregate[candidate]["early_outer_htf_by_material_K"] = {}
        for material in ("recA", "recAS"):
            values = [row["early_outer_htf_by_material_K"][material]
                      for row in candidate_rows]
            aggregate[candidate]["early_outer_htf_by_material_K"][material] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "seeds": list(SEEDS),
                "values": values,
            }
    return aggregate


def _gate(aggregate: dict) -> dict:
    """Compare each continuation with its composite starting checkpoint.

    There is intentionally no zero-auxiliary continuation branch in this
    six-branch budget.  The source checkpoint is the reference, so the report
    records that continuation and auxiliary effects are confounded.
    """
    reference = aggregate["composite_source_checkpoint"]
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
        early_seed_safe = all(
            candidate_value <= reference_value
            for candidate_value, reference_value in zip(
                metrics["early_outer_htf_K"]["values"],
                reference["early_outer_htf_K"]["values"],
            )
        )
        gates[candidate] = {
            "state_safe": bool(max(state_ratios.values()) <= 0.05),
            "entry_safe": bool(entry_safe),
            "material_field_safe": bool(material_safe),
            "early_outer_htf_improved_or_preserved": bool(
                metrics["early_outer_htf_K"]["mean"]
                <= reference["early_outer_htf_K"]["mean"]
            ),
            "three_seed_early_outer_htf_non_regression": bool(early_seed_safe),
            "max_state_regression_fraction": float(max(state_ratios.values())),
            "early_outer_htf_change_fraction": float(
                metrics["early_outer_htf_K"]["mean"] /
                reference["early_outer_htf_K"]["mean"] - 1.0
            ),
            "passed": bool(
                candidate != "composite_source_checkpoint"
                and max(state_ratios.values()) <= 0.05
                and entry_safe
                and material_safe
                and metrics["early_outer_htf_K"]["mean"]
                <= reference["early_outer_htf_K"]["mean"]
                and early_seed_safe
            ),
        }
    passed = [candidate for candidate, gate in gates.items() if gate["passed"]]
    selected = (
        min(passed, key=lambda name: aggregate[name]["early_outer_htf_K"]["mean"])
        if passed else None
    )
    return {"candidates": gates, "selected_candidate": selected}


def _source_rows(arrays: dict, validation_arrays: dict) -> dict[str, list[dict]]:
    rows = []
    for seed in SEEDS:
        model_path, _ = _source_paths(seed)
        rows.append(_validation(model_path, arrays, validation_arrays, list(VALIDATION_CASE_IDS)))
    return {"composite_source_checkpoint": rows}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new early-outer HTF experiment directory")
    source_protocol = _source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    settings = source_protocol["source_control_settings"]
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    rows = _source_rows(arrays, validation_arrays)
    source_validation = rows["composite_source_checkpoint"]
    protocol = {
        "status": "written_before_continuation",
        "experiment": "hro_htf_early_outer_screen_20261128_r1",
        "source_run": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_candidate": SOURCE_CANDIDATE,
        "candidates": CANDIDATES,
        "auxiliary_objectives": list(AUXILIARY_OBJECTIVES),
        "auxiliary_interpretation": (
            "c2s4 is the last supervised exchange field and is used as a proxy "
            "for c3s4 entrance/early HTF error; c3s4 is post-selection only."
        ),
        "protected_objectives": ["base_joint", "entry_field"],
        "seeds": list(SEEDS),
        "appended_updates_per_branch": UPDATES,
        "batch_cases": BATCH_CASES,
        "learning_rate": CONTINUATION_LR,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "data_sha256": hashes,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "selection_reference": "composite_source_checkpoint_per_seed",
        "selection_confound": (
            "No same-budget zero-auxiliary control was added within the approved "
            "six-branch budget; continuation and auxiliary effects are confounded."
        ),
        "selection_gates": {
            "state_block_regression_fraction_max": 0.05,
            "entry_sma_and_htf_non_regression": True,
            "recA_and_recAS_future_field_non_regression": True,
            "early_outer_htf_mean_improves_or_preserved": True,
            "early_outer_htf_three_seed_non_regression": True,
            "exact_checkpoint_replay": True,
        },
        "source_code_sha256": {
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "examples/hro_htf_early_outer_screen.py": sha(Path(__file__)),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "source_protocol_sha256": sha(SOURCE_ROOT / "protocol.json"),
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
            "A selected branch is an internal continuation checkpoint only; it "
            "does not replace the default model or establish c3s4 causality."
        ),
    }
    write(output / "protocol.json", protocol)
    write(output / "source_validation.json", {"rows": source_validation})
    branch_summaries = {}
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for candidate, strength in CANDIDATES.items():
            rows[candidate] = []
            for seed in SEEDS:
                source_model, source_state = _source_paths(seed)
                destination = output / candidate / f"s{seed}"
                branch_summaries[f"{candidate}/s{seed}"] = _run_branch(
                    destination, candidate, strength, seed, arrays, all_ids, hashes,
                    settings, source_model, source_state, protect_entry=True,
                    auxiliary_channel=1, auxiliary_objectives=AUXILIARY_OBJECTIVES,
                    source_protocol_path=SOURCE_ROOT / "protocol.json",
                    auxiliary_history_key="c2s4_early_outer_htf_auxiliary",
                )
                validation = _validation(
                    destination / "model.pt", arrays, validation_arrays,
                    list(VALIDATION_CASE_IDS),
                )
                write(destination / "validation.json", validation)
                rows[candidate].append(validation)
    aggregate = _aggregate_screen(rows)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_htf_early_outer_screening",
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
    rows = _source_rows(arrays, validation_arrays)
    replay_count = 0
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            rows[candidate] = []
            for seed in protocol["seeds"]:
                destination = output / candidate / f"s{seed}"
                model = HierarchicalStateOperator.load(destination / "model.pt")
                _verify_execution(destination, model)
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = _validation(
                    destination / "model.pt", arrays, validation_arrays,
                    protocol["validation_case_ids"],
                )
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                branch_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
                if branch_protocol.get("protected_objectives") != ["base_joint", "entry_field"]:
                    raise ValueError(f"Missing multi-constraint protection: {candidate}/s{seed}")
                if branch_protocol.get("late_field_objectives", [{}])[0].get("decoded_stages") != ["c2s4"]:
                    raise ValueError(f"Wrong training stage objective: {candidate}/s{seed}")
                rows[candidate].append(saved)
                replay_count += 1
    aggregate = _aggregate_screen(rows)
    gates = _gate(aggregate)
    if aggregate != summary["aggregate"]:
        raise ValueError("Aggregate validation mismatch")
    if gates != summary["gates"]:
        raise ValueError("Gate validation mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Screening result must not promote a default checkpoint")
    return {
        "status": "verified_hro_htf_early_outer_screening",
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

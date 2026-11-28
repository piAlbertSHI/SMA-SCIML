"""Matched-control screen for an all-radius mid-time HTF continuation.

The control and the auxiliary branch start from the same composite checkpoint,
saved optimizer state, and saved NumPy/PyTorch RNG state for each seed.  They
therefore use the same case/time sampling sequence; the only intended branch
difference is the protected mid-time HTF gradient.  Both branches use the
existing six fitting cases and two internal validation cases.  No historical
test cases or physical solver calls are used for selection.
"""

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .hro_gradient_surgery_screen import (
    BATCH_CASES,
    CONTINUATION_LR,
    UPDATES,
    _branch_validation,
    _case_subset,
    _run_branch,
    _verify_execution,
)
from .hro_htf_early_outer_screen import (
    SEEDS,
    SOURCE_CANDIDATE,
    SOURCE_ROOT,
    _source_paths,
    _source_protocol,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _aggregate, _predict
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_mid_matched_20261128_r1"
CANDIDATES = {
    "matched_continuation_control": 0.0,
    "matched_mid_htf_projection_002": 0.02,
}
AUXILIARY_OBJECTIVES = (
    {
        "material": "all",
        "channel": 1,
        "field_keys": ["c2s4"],
        "start_fraction": 0.20,
        "end_fraction": 0.60,
        "position_window": [0.0, 1.0],
        "weight": 1.0,
    },
)


def _source_paths_checked(seed: int) -> tuple[Path, Path]:
    model, state = _source_paths(seed)
    if not model.exists() or not state.exists():
        raise FileNotFoundError(f"Missing source checkpoint for seed {seed}")
    return model, state


def _window_metrics(model, arrays: dict, case_ids: list[str]) -> dict:
    prediction = _predict(model, arrays, case_ids)
    truth = arrays["fields"].numpy()
    predicted = prediction["fields"]
    times = np.linspace(0.0, 1.0, truth.shape[3])
    positions = np.linspace(0.0, 1.0, truth.shape[4])
    time_masks = {
        "entry": times == 0.0,
        "early": (times >= 1.0 / 49.0) & (times <= 0.20),
        "mid": (times > 0.20) & (times <= 0.60),
    }
    radial_masks = {
        "all": np.ones_like(positions, dtype=bool),
        "outer": positions >= 0.80,
    }

    def score(use: np.ndarray, time_mask: np.ndarray, radial_mask: np.ndarray, channel: int) -> float:
        error = predicted[use, 3, channel][:, time_mask][:, :, radial_mask] - truth[use, 3, channel][:, time_mask][:, :, radial_mask]
        return float(np.sqrt(np.mean(np.square(error))))

    all_use = np.ones(len(case_ids), dtype=bool)
    result = {
        "all": {
            "entry_sma_K": score(all_use, time_masks["entry"], radial_masks["all"], 0),
            "entry_htf_K": score(all_use, time_masks["entry"], radial_masks["all"], 1),
            "early_outer_htf_K": score(all_use, time_masks["early"], radial_masks["outer"], 1),
            "mid_htf_all_K": score(all_use, time_masks["mid"], radial_masks["all"], 1),
            "mid_htf_outer_K": score(all_use, time_masks["mid"], radial_masks["outer"], 1),
        },
        "by_material": {},
    }
    for material in ("recA", "recAS"):
        use = np.asarray(["_recas_" in case_id.lower() for case_id in case_ids])
        if material == "recA":
            use = ~use
        if not use.any():
            raise ValueError(f"No {material} case in validation split")
        result["by_material"][material] = {
            "entry_sma_K": score(use, time_masks["entry"], radial_masks["all"], 0),
            "entry_htf_K": score(use, time_masks["entry"], radial_masks["all"], 1),
            "early_outer_htf_K": score(use, time_masks["early"], radial_masks["outer"], 1),
            "mid_htf_all_K": score(use, time_masks["mid"], radial_masks["all"], 1),
            "mid_htf_outer_K": score(use, time_masks["mid"], radial_masks["outer"], 1),
        }
    return result


def _validation(model_path: Path, arrays: dict, validation_arrays: dict,
                validation_ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    result = _branch_validation(
        model_path, arrays, validation_arrays, validation_ids, auxiliary_channel=1,
    )
    result["window_metrics"] = _window_metrics(model, validation_arrays, validation_ids)
    return result


def _aggregate_window(rows: list[dict]) -> dict:
    def aggregate_values(values: list[float]) -> dict:
        return {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "seeds": list(SEEDS),
            "values": [float(value) for value in values],
        }

    result = {"all": {}, "by_material": {"recA": {}, "recAS": {}}}
    for scope in ("all", "by_material"):
        materials = (None,) if scope == "all" else ("recA", "recAS")
        for material in materials:
            key = scope if material is None else (scope, material)
            destination = result[scope] if material is None else result[scope][material]
            metric_names = rows[0]["window_metrics"][scope] if material is None else rows[0]["window_metrics"][scope][material]
            for metric_name in metric_names:
                values = [
                    row["window_metrics"][scope][metric_name]
                    if material is None else row["window_metrics"][scope][material][metric_name]
                    for row in rows
                ]
                destination[metric_name] = aggregate_values(values)
    return result


def _aggregate_screen(rows: dict[str, list[dict]]) -> dict:
    aggregate = _aggregate(
        {candidate: [row["base"] for row in candidate_rows]
         for candidate, candidate_rows in rows.items()},
        SEEDS,
    )
    for candidate, candidate_rows in rows.items():
        aggregate[candidate]["window_metrics"] = _aggregate_window(candidate_rows)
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
            _seedwise_safe(metrics["state"][key], reference["state"][key])
            or all(c <= r * 1.05 for c, r in zip(metrics["state"][key]["values"], reference["state"][key]["values"]))
            for key in metrics["state"]
        )
        entry_metrics = ["entry_sma_K", "entry_htf_K"]
        material_names = ("recA", "recAS")
        entry_safe = all(
            _seedwise_safe(
                metrics["window_metrics"]["by_material"][material][metric],
                reference["window_metrics"]["by_material"][material][metric],
            )
            for material in material_names for metric in entry_metrics
        )
        mid_safe = all(
            _seedwise_safe(
                metrics["window_metrics"]["by_material"][material][metric],
                reference["window_metrics"]["by_material"][material][metric],
            )
            for material in material_names for metric in ("mid_htf_all_K", "mid_htf_outer_K")
        ) and all(
            _seedwise_safe(metrics["window_metrics"]["all"][metric], reference["window_metrics"]["all"][metric])
            for metric in ("mid_htf_all_K", "mid_htf_outer_K")
        )
        material_field_safe = all(
            _seedwise_safe(
                metrics["per_material"][material]["combined_future_K"],
                reference["per_material"][material]["combined_future_K"],
            )
            for material in material_names
        )
        early_safe = all(
            _seedwise_safe(
                metrics["window_metrics"]["by_material"][material]["early_outer_htf_K"],
                reference["window_metrics"]["by_material"][material]["early_outer_htf_K"],
            )
            for material in material_names
        ) and _seedwise_safe(
            metrics["window_metrics"]["all"]["early_outer_htf_K"],
            reference["window_metrics"]["all"]["early_outer_htf_K"],
        )
        gates[candidate] = {
            "state_safe_mean": bool(max(state_ratios.values()) <= 0.05),
            "state_safe_each_seed_within_5_percent": bool(state_seed_safe),
            "per_material_entry_safe_each_seed": bool(entry_safe),
            "mid_htf_safe_each_seed": bool(mid_safe),
            "material_future_field_safe_each_seed": bool(material_field_safe),
            "early_outer_htf_safe_each_seed": bool(early_safe),
            "max_state_regression_fraction_mean": float(max(state_ratios.values())),
            "passed": bool(
                candidate != "matched_continuation_control"
                and max(state_ratios.values()) <= 0.05
                and state_seed_safe
                and entry_safe
                and mid_safe
                and material_field_safe
                and early_safe
            ),
        }
    passed = [candidate for candidate, gate in gates.items() if gate["passed"]]
    selected = min(passed, key=lambda name: aggregate[name]["window_metrics"]["all"]["mid_htf_all_K"]["mean"]) if passed else None
    return {"candidates": gates, "selected_candidate": selected}


def _source_rows(arrays: dict, validation_arrays: dict) -> dict[str, list[dict]]:
    rows = []
    for seed in SEEDS:
        model_path, _ = _source_paths_checked(seed)
        validation = _validation(model_path, arrays, validation_arrays, list(VALIDATION_CASE_IDS))
        validation["seed"] = int(seed)
        rows.append(validation)
    return {"source_checkpoint": rows}


def preflight() -> dict:
    """Validate the fixed source bundle without creating an experiment output."""
    source_protocol = _source_protocol()
    arrays, all_ids, hashes = training_data()
    expected_ids = set(FIT_CASE_IDS + VALIDATION_CASE_IDS)
    if set(all_ids) != expected_ids:
        raise ValueError("Training snapshot split changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    if source_protocol.get("sealed_test_cases_opened") is not False:
        raise ValueError("Source bundle opened historical test cases")
    if source_protocol.get("fresh_solver_calls") != 0:
        raise ValueError("Source bundle records physical solver calls")
    if source_protocol.get("data_sha256") != hashes:
        raise ValueError("Source bundle data checksum changed")
    source_checkpoint_sha256 = {}
    source_training_state_sha256 = {}
    for seed in SEEDS:
        model_path, state_path = _source_paths_checked(seed)
        source_checkpoint_sha256[str(seed)] = sha(model_path)
        source_training_state_sha256[str(seed)] = sha(state_path)
    source_validation = _source_rows(arrays, validation_arrays)
    return {
        "status": "preflight_hro_htf_mid_matched_screen",
        "source_run": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_candidate": SOURCE_CANDIDATE,
        "seeds": list(SEEDS),
        "appended_updates_per_branch": UPDATES,
        "batch_cases": BATCH_CASES,
        "learning_rate": CONTINUATION_LR,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "data_sha256": hashes,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_training_state_sha256": source_training_state_sha256,
        "source_validation": source_validation,
        "auxiliary_objectives": list(AUXILIARY_OBJECTIVES),
        "protected_objectives": ["base_joint", "entry_field"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "historical_test_cases_opened": False,
        "candidate_promoted": False,
    }


def _assert_matched_branch_provenance(root: Path, seed: int) -> None:
    control = root / "matched_continuation_control" / f"s{seed}"
    candidate = root / "matched_mid_htf_projection_002" / f"s{seed}"
    control_protocol = json.loads((control / "protocol.json").read_text(encoding="utf-8"))
    candidate_protocol = json.loads((candidate / "protocol.json").read_text(encoding="utf-8"))
    for key in ("source_checkpoint_sha256", "source_training_state_sha256", "appended_updates", "batch_cases", "learning_rate"):
        if control_protocol.get(key) != candidate_protocol.get(key):
            raise ValueError(f"Matched branch provenance mismatch for seed {seed}: {key}")
    control_history = json.loads((control / "history.json").read_text(encoding="utf-8"))
    candidate_history = json.loads((candidate / "history.json").read_text(encoding="utf-8"))
    if len(control_history) != UPDATES or len(candidate_history) != UPDATES:
        raise ValueError(f"Matched history update count mismatch for seed {seed}")
    for control_step, candidate_step in zip(control_history, candidate_history):
        for key in ("train_case_ids", "time_indices", "position_indices"):
            if control_step.get(key) != candidate_step.get(key):
                raise ValueError(f"Matched sampling mismatch for seed {seed}, key {key}")


def _protocol(source_protocol: dict, hashes: dict) -> dict:
    return {
        "status": "written_before_matched_continuation",
        "experiment": "hro_htf_mid_matched_20261128_r1",
        "source_run": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_candidate": SOURCE_CANDIDATE,
        "candidates": CANDIDATES,
        "auxiliary_objectives": list(AUXILIARY_OBJECTIVES),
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
            path: sha(ROOT / path)
            for path in (
                "examples/hro_htf_mid_matched_screen.py",
                "examples/hro_htf_early_outer_screen.py",
                "examples/hro_gradient_surgery_screen.py",
                "SciML/models/v13/gradient_surgery.py",
                "SciML/models/v13/hierarchical_operator.py",
            )
        },
        "source_protocol_sha256": sha(SOURCE_ROOT / "protocol.json"),
        "source_checkpoint_sha256": {
            str(seed): {
                "model": sha(_source_paths_checked(seed)[0]),
                "training_state": sha(_source_paths_checked(seed)[1]),
            }
            for seed in SEEDS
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


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new matched-screen directory")
    source_protocol = _source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    write(output / "protocol.json", _protocol(source_protocol, hashes))
    rows = _source_rows(arrays, validation_arrays)
    branch_rows = {}
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, strength in CANDIDATES.items():
            branch_rows[candidate] = []
            for seed in SEEDS:
                source_model, source_state = _source_paths_checked(seed)
                destination = output / candidate / f"s{seed}"
                branch_summaries[f"{candidate}/s{seed}"] = _run_branch(
                    destination, candidate, strength, seed, arrays, all_ids, hashes,
                    source_protocol["source_control_settings"], source_model, source_state,
                    protect_entry=True,
                    auxiliary_channel=1,
                    auxiliary_objectives=AUXILIARY_OBJECTIVES,
                    source_protocol_path=SOURCE_ROOT / "protocol.json",
                    auxiliary_history_key="mid_htf_auxiliary",
                )
                validation = _validation(destination / "model.pt", arrays, validation_arrays, list(VALIDATION_CASE_IDS))
                write(destination / "validation.json", validation)
                branch_rows[candidate].append(validation)
        for seed in SEEDS:
            _assert_matched_branch_provenance(output, seed)
        for branch_summary in branch_summaries.values():
            branch_summary["matched_sampling_sequence_verified"] = True
    aggregate = _aggregate_screen(branch_rows)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_htf_mid_matched_screening",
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


def recover(source_output: Path, output: Path = DEFAULT_OUTPUT) -> dict:
    """Recover a completed training bundle whose original aggregation failed.

    Only the six already-written checkpoints are copied and replayed.  No
    training step is executed; the source directory is never modified.
    """
    source_output = source_output.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Use a new recovery directory")
    source_protocol_path = source_output / "protocol.json"
    if not source_protocol_path.exists():
        raise FileNotFoundError(f"Missing failed-run protocol: {source_protocol_path}")
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    if source_protocol.get("experiment") != "hro_htf_mid_matched_20261128_r1":
        raise ValueError("Recovery input is not the registered mid-time matched screen")
    for candidate in CANDIDATES:
        for seed in SEEDS:
            branch = source_output / candidate / f"s{seed}"
            for filename in ("model.pt", "training_state.pt", "execution_arrays.npz", "history.json", "run_summary.json"):
                if not (branch / filename).exists():
                    raise FileNotFoundError(f"Incomplete recovery branch: {branch / filename}")
    source_root_protocol = _source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = _protocol(source_root_protocol, hashes)
    protocol["recovered_from"] = source_output.relative_to(ROOT).as_posix()
    protocol["recovery_input_protocol_sha256"] = sha(source_protocol_path)
    protocol["fresh_training_calls"] = 0
    write(output / "protocol.json", protocol)
    branch_rows = {}
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate in CANDIDATES:
            branch_rows[candidate] = []
            for seed in SEEDS:
                source_branch = source_output / candidate / f"s{seed}"
                destination = output / candidate / f"s{seed}"
                destination.mkdir(parents=True)
                for source_file in source_branch.iterdir():
                    if source_file.name == "validation.json":
                        continue
                    shutil.copy2(source_file, destination / source_file.name)
                model = HierarchicalStateOperator.load(destination / "model.pt")
                _verify_execution(destination, model)
                validation = _validation(destination / "model.pt", arrays, validation_arrays, list(VALIDATION_CASE_IDS))
                write(destination / "validation.json", validation)
                branch_rows[candidate].append(validation)
                branch_summaries[f"{candidate}/s{seed}"] = {
                    "recovered": True,
                    "source_branch": (source_branch.relative_to(ROOT).as_posix()),
                    "checkpoint_replay_exact": True,
                    "fresh_training_calls": 0,
                    "fresh_solver_calls": 0,
                }
        for seed in SEEDS:
            _assert_matched_branch_provenance(output, seed)
        for branch_summary in branch_summaries.values():
            branch_summary["matched_sampling_sequence_verified"] = True
    aggregate = _aggregate_screen(branch_rows)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_htf_mid_matched_screening_recovered",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "recovered_from": source_output.relative_to(ROOT).as_posix(),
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
                model = HierarchicalStateOperator.load(destination / "model.pt")
                _verify_execution(destination, model)
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = _validation(destination / "model.pt", arrays, validation_arrays, protocol["validation_case_ids"])
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                branch_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
                if branch_protocol.get("protected_objectives") != ["base_joint", "entry_field"]:
                    raise ValueError(f"Missing protected objectives: {candidate}/s{seed}")
                branch_rows[candidate].append(saved)
                replay_count += 1
        for seed in protocol["seeds"]:
            _assert_matched_branch_provenance(output, int(seed))
    aggregate = _aggregate_screen(branch_rows)
    gates = _gate(aggregate)
    if aggregate != summary["aggregate"] or gates != summary["gates"]:
        raise ValueError("Matched aggregate or gate mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Matched screen cannot promote a candidate")
    return {
        "status": "verified_hro_htf_mid_matched_screening",
        "checkpoint_replays": replay_count,
        "scores_recomputed": True,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "selected_candidate": gates["selected_candidate"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--recover-from", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight()
    elif args.verify_only:
        result = verify(args.output)
    elif args.recover_from is not None:
        result = recover(args.recover_from, args.output)
    else:
        result = run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

"""Screen a protected radial-window terminal-SMA refinement.

The screen continues the selected composite checkpoint with a matched
ordinary continuation and two active-set candidates. The candidates retain
the late HTF objective and replace the all-radius terminal SMA objective with
a recAS window over normalized radius 0.25--0.80. This module is prepared for
an approved run and does not run on import.
"""

import argparse
import copy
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
    _aggregate,
    _branch_validation,
    _case_subset,
    _run_branch,
    _verify_execution,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _predict, _rmse
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_radial_composite_screen_20261127_r1"
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
SOURCE_BRANCH = SOURCE_ROOT / "composite_projection_010"
SOURCE_PROTOCOL = SOURCE_ROOT / "protocol.json"
RADIAL_WINDOW = (0.25, 0.80)
CANDIDATES = {
    "radial_continuation_control": 0.0,
    "radial_projection_005": 0.05,
    "radial_projection_010": 0.10,
}
AUXILIARY_OBJECTIVES = (
    {"channel": 1, "start_fraction": 0.5, "weight": 1.0},
    {
        "channel": 0,
        "start_fraction": 0.9,
        "weight": 0.5,
        "position_window": list(RADIAL_WINDOW),
    },
)


def _source_paths(seed: int) -> tuple[Path, Path]:
    branch = SOURCE_BRANCH / f"s{seed}"
    return branch / "model.pt", branch / "training_state.pt"


def _load_source_protocol() -> dict:
    protocol = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("experiment") != "hro_composite_late_field_screen_20261127_r1":
        raise ValueError("Unexpected composite source experiment")
    if tuple(protocol.get("seeds", ())) != SEEDS:
        raise ValueError("Composite source seed set changed")
    settings = protocol.get("source_control_settings")
    if not isinstance(settings, dict):
        raise ValueError("Composite source has no control settings")
    if int(protocol.get("appended_updates_per_branch", -1)) != UPDATES:
        raise ValueError("Composite source update count changed")
    for seed in SEEDS:
        model, state = _source_paths(seed)
        if not model.exists() or not state.exists():
            raise FileNotFoundError(f"Missing composite source checkpoint for seed {seed}")
    return protocol


def preflight() -> dict[str, object]:
    """Validate the registered source bundle without fitting or writing output."""
    source_protocol = _load_source_protocol()
    arrays, all_ids, hashes = training_data()
    if hashes != source_protocol["data_sha256"]:
        raise ValueError("Training snapshot checksum changed")
    expected_ids = set(source_protocol["fit_case_ids"]) | set(source_protocol["validation_case_ids"])
    if set(all_ids) != expected_ids or len(all_ids) != len(expected_ids):
        raise ValueError("Training snapshot split changed")
    source_code_hashes = {
        relative: {
            "historical_sha256": expected,
            "current_sha256": sha(ROOT / relative),
        }
        for relative, expected in source_protocol["source_code_sha256"].items()
    }
    source_code_drift = [
        relative
        for relative, values in source_code_hashes.items()
        if values["historical_sha256"] != values["current_sha256"]
    ]
    source_run_protocol = ROOT / source_protocol["source_run"] / "protocol.json"
    source_run_summary = ROOT / source_protocol["source_run"] / "summary.json"
    if sha(source_run_protocol) != source_protocol["source_run_protocol_sha256"]:
        raise ValueError("Historical source-run protocol changed")
    if sha(source_run_summary) != source_protocol["source_run_summary_sha256"]:
        raise ValueError("Historical source-run summary changed")
    source_summary_path = SOURCE_ROOT / "summary.json"
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    source_artifacts = source_summary.get("artifacts", {})
    checkpoint_hashes = {}
    for seed in SEEDS:
        model_path, state_path = _source_paths(seed)
        expected = {
            "model": source_artifacts[f"{SOURCE_BRANCH.name}/s{seed}/model.pt"],
            "training_state": source_artifacts[f"{SOURCE_BRANCH.name}/s{seed}/training_state.pt"],
        }
        actual = {"model": sha(model_path), "training_state": sha(state_path)}
        if actual != expected:
            raise ValueError(f"Composite source checkpoint changed for seed {seed}")
        checkpoint_hashes[str(seed)] = actual
    return {
        "status": "passed_hro_radial_composite_preflight",
        "source_experiment": source_protocol["experiment"],
        "source_protocol_sha256": sha(SOURCE_PROTOCOL),
        "source_summary_sha256": sha(SOURCE_ROOT / "summary.json"),
        "source_checkpoint_binding": "source summary artifact hashes",
        "fit_case_count": len(source_protocol["fit_case_ids"]),
        "validation_case_count": len(source_protocol["validation_case_ids"]),
        "source_checkpoint_count": len(checkpoint_hashes),
        "source_code_count": len(source_protocol["source_code_sha256"]),
        "source_code_hashes": source_code_hashes,
        "source_code_drift": source_code_drift,
        "source_code_refresh_required": bool(source_code_drift),
        "output_exists": DEFAULT_OUTPUT.exists(),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }


def _terminal_score(model, arrays, case_ids, channel: int, window=None) -> float:
    prediction = _predict(model, arrays, case_ids)
    truth = arrays["fields"].numpy()
    use = np.asarray(["_recas_" in case_id.lower() for case_id in case_ids])
    times = np.linspace(0.0, 1.0, truth.shape[3])
    late = times >= 0.9
    positions = np.linspace(0.0, 1.0, truth.shape[4])
    radial = slice(None) if window is None else (positions >= window[0]) & (positions <= window[1])
    return _rmse(
        prediction["fields"][use, :, channel][:, :, late, :][..., radial],
        truth[use, :, channel][:, :, late, :][..., radial],
    )


def _validation(model_path: Path, arrays: dict, validation_arrays: dict,
                validation_ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    result = _branch_validation(
        model_path, arrays, validation_arrays, validation_ids, auxiliary_channel=1,
    )
    result["recAS_terminal_sma_K"] = _terminal_score(model, validation_arrays, validation_ids, 0)
    result["recAS_radial_terminal_sma_K"] = _terminal_score(
        model, validation_arrays, validation_ids, 0, RADIAL_WINDOW,
    )
    return result


def _aggregate_results(rows: dict[str, list[dict]]) -> dict:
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
        for key in ("recAS_late_sma_K", "recAS_late_htf_K",
                    "recAS_terminal_sma_K", "recAS_radial_terminal_sma_K"):
            values = [row[key] for row in candidate_rows]
            aggregate[candidate][key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "seeds": list(SEEDS),
                "values": values,
            }
    return aggregate


def _gate(aggregate: dict) -> dict:
    reference = aggregate["radial_continuation_control"]
    gates = {}
    tracked = (
        "recAS_late_sma_K", "recAS_late_htf_K",
        "recAS_terminal_sma_K", "recAS_radial_terminal_sma_K",
    )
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
        mean_safe = {
            key: metrics[key]["mean"] <= reference[key]["mean"] for key in tracked
        }
        seed_safe = {
            key: all(
                candidate_value <= reference_value
                for candidate_value, reference_value in zip(
                    metrics[key]["values"], reference[key]["values"]
                )
            )
            for key in tracked
        }
        gates[candidate] = {
            "state_safe": bool(max(state_ratios.values()) <= 0.05),
            "entry_safe": bool(entry_safe),
            "material_field_safe": bool(material_safe),
            "mean_non_regression": mean_safe,
            "three_seed_non_regression": seed_safe,
            "max_state_regression_fraction": float(max(state_ratios.values())),
            "radial_terminal_sma_change_fraction": float(
                metrics["recAS_radial_terminal_sma_K"]["mean"] /
                reference["recAS_radial_terminal_sma_K"]["mean"] - 1.0
            ),
            "passed": bool(
                candidate != "radial_continuation_control"
                and max(state_ratios.values()) <= 0.05
                and entry_safe
                and material_safe
                and all(mean_safe.values())
                and all(seed_safe.values())
            ),
        }
    passed = [candidate for candidate, gate in gates.items() if gate["passed"]]
    selected = min(
        passed,
        key=lambda name: aggregate[name]["recAS_radial_terminal_sma_K"]["mean"],
    ) if passed else None
    return {"candidates": gates, "selected_candidate": selected}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new radial composite experiment directory")
    source_protocol = _load_source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    settings = copy.deepcopy(source_protocol["source_control_settings"])
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_continuation",
        "experiment": "hro_radial_composite_screen_20261127_r1",
        "candidates": CANDIDATES,
        "auxiliary_objectives": list(AUXILIARY_OBJECTIVES),
        "protected_objectives": ["base_joint", "entry_field"],
        "seeds": list(SEEDS),
        "appended_updates_per_branch": UPDATES,
        "batch_cases": BATCH_CASES,
        "learning_rate": CONTINUATION_LR,
        "source_run": SOURCE_BRANCH.relative_to(ROOT).as_posix(),
        "source_protocol": SOURCE_PROTOCOL.relative_to(ROOT).as_posix(),
        "source_control_settings": settings,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "data_sha256": hashes,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "selection_gates": {
            "state_block_regression_fraction_max": 0.05,
            "entry_sma_and_htf_non_regression": True,
            "recA_and_recAS_future_field_non_regression": True,
            "late_htf_non_regression": True,
            "terminal_sma_non_regression": True,
            "radial_terminal_sma_non_regression": True,
            "three_seed_non_regression": True,
            "exact_checkpoint_replay": True,
        },
        "source_code_sha256": {
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "examples/hro_radial_composite_screen.py": sha(Path(__file__)),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
        },
        "source_checkpoint_code_sha256": source_protocol["source_code_sha256"],
        "source_code_drift": [
            relative
            for relative, expected in source_protocol["source_code_sha256"].items()
            if sha(ROOT / relative) != expected
        ],
        "source_checkpoint_binding": "source summary artifact hashes",
        "source_protocol_sha256": sha(SOURCE_PROTOCOL),
        "source_summary_sha256": sha(SOURCE_ROOT / "summary.json"),
        "source_checkpoint_sha256": {
            str(seed): {"model": sha(_source_paths(seed)[0]), "training_state": sha(_source_paths(seed)[1])}
            for seed in SEEDS
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "interpretation_limit": "A selected candidate remains an internal continuation screen and is not a default-model promotion.",
    }
    write(output / "protocol.json", protocol)
    rows = {candidate: [] for candidate in CANDIDATES}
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
                    source_protocol_path=SOURCE_PROTOCOL,
                )
                validation = _validation(destination / "model.pt", arrays, validation_arrays, list(VALIDATION_CASE_IDS))
                write(destination / "validation.json", validation)
                rows[candidate].append(validation)
    aggregate = _aggregate_results(rows)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_radial_composite_screening",
        "fresh_training_calls": len(CANDIDATES) * len(SEEDS),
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
    output = Path(output)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot checksum changed")
    source_protocol = _load_source_protocol()
    if sha(SOURCE_PROTOCOL) != protocol["source_protocol_sha256"]:
        raise ValueError("Source protocol changed")
    for relative, expected in protocol["source_code_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Radial screen source changed: {relative}")
    if protocol["source_checkpoint_code_sha256"] != source_protocol["source_code_sha256"]:
        raise ValueError("Historical source-code binding changed")
    expected_drift = [
        relative
        for relative, expected in source_protocol["source_code_sha256"].items()
        if sha(ROOT / relative) != expected
    ]
    if protocol.get("source_code_drift") != expected_drift:
        raise ValueError("Historical source-code drift record changed")
    validation_arrays = _case_subset(arrays, all_ids, protocol["validation_case_ids"])
    rows = {candidate: [] for candidate in protocol["candidates"]}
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
                if branch_protocol.get("source_run_protocol") != protocol["source_protocol"]:
                    raise ValueError(f"Source protocol binding mismatch: {candidate}/s{seed}")
                if branch_protocol.get("protected_objectives") != ["base_joint", "entry_field"]:
                    raise ValueError(f"Missing active-set protection: {candidate}/s{seed}")
                rows[candidate].append(saved)
                replay_count += 1
    aggregate = _aggregate_results(rows)
    gates = _gate(aggregate)
    if aggregate != summary["aggregate"]:
        raise ValueError("Aggregate validation mismatch")
    if gates != summary["gates"]:
        raise ValueError("Gate validation mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Screening result must not promote a default checkpoint")
    return {"status": "verified_hro_radial_composite_screening", "checkpoint_replays": replay_count,
            "scores_recomputed": True, "fresh_solver_calls": 0,
            "sealed_test_cases_opened": False, "selected_candidate": gates["selected_candidate"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only and args.verify_only:
        parser.error("--preflight-only and --verify-only are mutually exclusive")
    result = preflight() if args.preflight_only else verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

"""Audit temporal/radial trade-offs in the early-outer HTF continuation.

Internal validation is re-inferred from saved checkpoints. Historical
three-cycle predictions are read from the completed post-selection archive and
used descriptively only; they are not a selection or training signal.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audit_hro_htf_early_outer_postselection import _fixed_three_cycle_rows
from .hro_internal_validation import (
    VALIDATION_CASE_IDS,
    _case_subset,
    _material,
    _predict,
)
from .multicycle_multistep import ROOT, data as historical_data, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


SEEDS = (20261121, 20261122, 20261123)
SOURCE_RUN = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010"
CANDIDATE_RUN = ROOT / "evidence/local_studies/hro_htf_early_outer_screen_20261128_r1/early_outer_htf_projection_005"
POSTSELECTION_RUN = ROOT / "evidence/local_studies/hro_htf_early_outer_postselection_20261128_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_early_outer_tradeoff_20261128_r1"
MODEL_RUNS = {
    "composite_source": SOURCE_RUN,
    "selected_early_outer": CANDIDATE_RUN,
}


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _case_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict:
    if prediction.shape != truth.shape or prediction.ndim != 2:
        raise ValueError("Expected matching time-by-radius fields")
    times = np.linspace(0.0, 1.0, prediction.shape[0])
    positions = np.linspace(0.0, 1.0, prediction.shape[1])
    time_masks = {
        "entry": times == 0.0,
        "early": (times >= 1.0 / 49.0) & (times <= 0.20),
        "mid": (times > 0.20) & (times <= 0.60),
        "late": times > 0.60,
        "future": times > 0.0,
    }
    radial_masks = {
        "all": np.ones_like(positions, dtype=bool),
        "inner": positions <= 0.20,
        "middle": (positions > 0.20) & (positions < 0.80),
        "outer": positions >= 0.80,
    }
    error = prediction - truth
    result = {}
    for time_name, time_mask in time_masks.items():
        radial_names = ("all",) if time_name == "entry" else tuple(radial_masks)
        for radial_name in radial_names:
            result[f"{time_name}_{radial_name}_K"] = _rmse(
                error[time_mask][:, radial_masks[radial_name]]
            )
    return result


def _paired_row(cohort: str, case_id: str, seed: int,
                reference: dict, candidate: dict) -> dict:
    if reference.keys() != candidate.keys():
        raise ValueError("Reference/candidate metric sets differ")
    return {
        "cohort": cohort,
        "case_id": case_id,
        "material": _material(case_id),
        "seed": int(seed),
        "metrics": {
            name: {
                "reference_RMSE_K": reference[name],
                "candidate_RMSE_K": candidate[name],
                "relative_change_percent": (
                    100.0 * (candidate[name] / reference[name] - 1.0)
                    if reference[name] else None
                ),
            }
            for name in reference
        },
    }


def _aggregate_rows(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        groups.setdefault((row["cohort"], row["case_id"]), []).append(row)
    result = []
    for (cohort, case_id), group in sorted(groups.items()):
        metric_names = tuple(group[0]["metrics"])
        metrics = {}
        for name in metric_names:
            reference = [row["metrics"][name]["reference_RMSE_K"] for row in group]
            candidate = [row["metrics"][name]["candidate_RMSE_K"] for row in group]
            relative = [row["metrics"][name]["relative_change_percent"] for row in group]
            metrics[name] = {
                "reference_mean_RMSE_K": float(np.mean(reference)),
                "candidate_mean_RMSE_K": float(np.mean(candidate)),
                "relative_change_percent": float(
                    100.0 * (np.mean(candidate) / np.mean(reference) - 1.0)
                ) if np.mean(reference) else None,
                "per_seed_relative_change_percent": relative,
            }
        result.append({
            "cohort": cohort,
            "case_id": case_id,
            "material": group[0]["material"],
            "seed_count": len(group),
            "metrics": metrics,
        })
    return result


def _parameter_delta(seed: int) -> dict:
    source = HierarchicalStateOperator.load(SOURCE_RUN / f"s{seed}/model.pt")
    candidate = HierarchicalStateOperator.load(CANDIDATE_RUN / f"s{seed}/model.pt")
    source_parameters = dict(source.named_parameters())
    candidate_parameters = dict(candidate.named_parameters())
    if source_parameters.keys() != candidate_parameters.keys():
        raise ValueError("Source and candidate parameter layouts differ")
    totals = {}
    for name, source_value in source_parameters.items():
        module = name.split(".", 1)[0]
        entry = totals.setdefault(module, {"delta_sq": 0.0, "source_sq": 0.0, "parameter_count": 0})
        difference = candidate_parameters[name].detach() - source_value.detach()
        entry["delta_sq"] += float(torch.sum(difference.square()))
        entry["source_sq"] += float(torch.sum(source_value.detach().square()))
        entry["parameter_count"] += source_value.numel()
    return {
        module: {
            "relative_parameter_delta_l2": float(np.sqrt(values["delta_sq"] / values["source_sq"]))
            if values["source_sq"] else None,
            "parameter_count": values["parameter_count"],
        }
        for module, values in sorted(totals.items())
    }


def _analyze() -> dict:
    training_arrays, training_ids, training_hashes = training_data()
    validation_arrays = _case_subset(training_arrays, training_ids, VALIDATION_CASE_IDS)
    historical, historical_provenance = historical_data()
    rows = {"internal_validation": [], "historical_three_cycle_descriptive": []}
    parameter_deltas = {}

    for seed in SEEDS:
        parameter_deltas[str(seed)] = _parameter_delta(seed)
        predictions = {}
        for name, run_root in MODEL_RUNS.items():
            model = HierarchicalStateOperator.load(run_root / f"s{seed}/model.pt")
            predictions[name] = _predict(
                model, validation_arrays, list(VALIDATION_CASE_IDS),
            )["fields"][:, 3, 1]
        validation_truth = validation_arrays["fields"].numpy()[:, 3, 1]
        for index, case_id in enumerate(VALIDATION_CASE_IDS):
            reference = _case_metrics(predictions["composite_source"][index], validation_truth[index])
            candidate = _case_metrics(predictions["selected_early_outer"][index], validation_truth[index])
            rows["internal_validation"].append(
                _paired_row("internal_validation_c2s4", case_id, seed, reference, candidate)
            )

        test_rows = _fixed_three_cycle_rows(historical)
        test_case_indices = historical["field_case_index"][test_rows]
        test_case_ids = historical["case_ids"][test_case_indices]
        if len(test_rows) != 2:
            raise ValueError("Expected the two fixed historical three-cycle stage-4 rows")
        truth = historical["field_truth"][test_rows, 1]
        for name, run_root in MODEL_RUNS.items():
            prediction_path = POSTSELECTION_RUN / name / f"s{seed}/test_predictions.npz"
            prediction = np.load(prediction_path, allow_pickle=False)["field"][test_rows, 1]
            if name == "composite_source":
                source_prediction = prediction
            else:
                candidate_prediction = prediction
        for index, case_id in enumerate(test_case_ids.tolist()):
            reference = _case_metrics(source_prediction[index], truth[index])
            candidate = _case_metrics(candidate_prediction[index], truth[index])
            rows["historical_three_cycle_descriptive"].append(
                _paired_row("historical_c3s4_descriptive_only", str(case_id), seed, reference, candidate)
            )

    return {
        "rows": rows,
        "aggregates": {
            cohort: _aggregate_rows(values) for cohort, values in rows.items()
        },
        "parameter_delta_by_seed": parameter_deltas,
        "training_data_sha256": training_hashes,
        "historical_data_sha256": sha(ROOT / "data/historical12_state.npz"),
        "historical_provenance_sha256": historical_provenance["snapshot_sha256"],
    }


def _protocol() -> dict:
    screen_root = ROOT / "evidence/local_studies/hro_htf_early_outer_screen_20261128_r1"
    screen_protocol = screen_root / "protocol.json"
    post_protocol = POSTSELECTION_RUN / "protocol.json"
    screen_summary = screen_root / "summary.json"
    post_summary = POSTSELECTION_RUN / "summary.json"
    data_path = ROOT / "data/historical12_state.npz"
    protocol = {
        "status": "written_before_tradeoff_audit",
        "experiment": "hro_htf_early_outer_tradeoff_20261128_r1",
        "analysis_only": True,
        "seeds": list(SEEDS),
        "source_run": SOURCE_RUN.relative_to(ROOT).as_posix(),
        "candidate_run": CANDIDATE_RUN.relative_to(ROOT).as_posix(),
        "postselection_archive": POSTSELECTION_RUN.relative_to(ROOT).as_posix(),
        "internal_validation_case_ids": list(VALIDATION_CASE_IDS),
        "internal_validation_field": "c2s4",
        "historical_rows": "fixed third-cycle stage-4 rows from the two previously opened test cases",
        "historical_test_role": "descriptive audit only; excluded from candidate selection and training",
        "time_windows": {
            "entry": [0.0, 0.0],
            "early": [1.0 / 49.0, 0.20],
            "mid": [0.20, 0.60],
            "late": [0.60, 1.0],
            "future": [0.0, 1.0],
        },
        "radial_windows": {"inner": [0.0, 0.20], "middle": [0.20, 0.80], "outer": [0.80, 1.0]},
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "candidate_promoted": False,
        "screen_protocol_sha256": sha(screen_protocol),
        "screen_summary_sha256": sha(screen_summary),
        "postselection_protocol_sha256": sha(post_protocol),
        "postselection_summary_sha256": sha(post_summary),
        "historical_data_sha256": sha(data_path),
        "source_checkpoint_sha256": {
            run_name: {str(seed): sha(run_root / f"s{seed}/model.pt") for seed in SEEDS}
            for run_name, run_root in MODEL_RUNS.items()
        },
        "postselection_prediction_sha256": {
            run_name: {
                str(seed): sha(POSTSELECTION_RUN / run_name / f"s{seed}/test_predictions.npz")
                for seed in SEEDS
            }
            for run_name in MODEL_RUNS
        },
        "source_code_sha256": {
            path: sha(ROOT / path)
            for path in (
                "examples/audit_hro_htf_early_outer_tradeoff.py",
                "examples/audit_hro_htf_early_outer_postselection.py",
                "examples/hro_internal_validation.py",
                "examples/train_hierarchical.py",
                "SciML/models/v13/hierarchical_operator.py",
            )
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "interpretation_limit": (
            "Seed-wise comparisons reuse the same two validation cases. They are not independent-case confidence intervals. "
            "The historical third-cycle test cohort was opened in the prior post-selection audit and is descriptive only."
        ),
    }
    return protocol


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new trade-off audit directory")
    output.mkdir(parents=True)
    protocol = _protocol()
    write(output / "protocol.json", protocol)
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        analysis = _analyze()
    write(output / "analysis.json", analysis)
    summary = {
        "status": "completed_hro_htf_early_outer_tradeoff_audit",
        "elapsed_seconds": float(time.perf_counter() - started),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "candidate_promoted": False,
        "analysis": analysis,
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "internal_validation_cases": len(VALIDATION_CASE_IDS),
        "historical_test_role": "descriptive_only",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "elapsed_seconds": summary["elapsed_seconds"],
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if protocol != _protocol():
        raise ValueError("Audit input or source hashes changed")
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Audit artifact hash mismatch: {relative}")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        replay = _analyze()
    saved = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    if replay != saved or replay != summary["analysis"]:
        raise ValueError("Trade-off audit replay mismatch")
    if summary.get("fresh_training_calls") != 0 or summary.get("fresh_solver_calls") != 0:
        raise ValueError("Unexpected training or solver call recorded")
    if summary.get("candidate_promoted"):
        raise ValueError("Diagnostic audit cannot promote a candidate")
    return {
        "status": "verified_hro_htf_early_outer_tradeoff_audit",
        "seeds_replayed": len(SEEDS),
        "source_candidate_pairs_replayed": len(SEEDS) * len(MODEL_RUNS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

"""Post-selection three-cycle replay for the matched mid-time HTF screen.

The internal screen is already complete and verified.  This audit opens the
historical test cohort only after selection and compares the composite source
checkpoint with the selected continuation.  It does not retrain, select a
candidate, or call the physical solver.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import cohorts, infer
from .multicycle_multistep import ROOT, data, write
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_mid_matched_postselection_20261128_r1"
SCREEN_ROOT = ROOT / "evidence/local_studies/hro_htf_mid_matched_20261128_r1"
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
SEEDS = (20261121, 20261122, 20261123)
RUNS = {
    "composite_source": SOURCE_ROOT / "composite_projection_010",
    "selected_mid_htf": SCREEN_ROOT / "matched_mid_htf_projection_002",
}


def _fixed_three_cycle_rows(d: dict) -> np.ndarray:
    fixed = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    rows = np.flatnonzero(
        np.isin(d["field_case_index"], fixed)
        & (d["field_cycle"] == 3)
        & (d["field_stage"] == 4)
    )
    if len(fixed) != 2 or len(rows) != 2:
        raise ValueError("Historical fixed three-cycle cohort changed")
    return rows


def _localized_metrics(prediction: dict, d: dict, rows: np.ndarray) -> dict:
    truth = d["field_truth"][rows]
    predicted = prediction["field"][rows]
    times = np.linspace(0.0, 1.0, truth.shape[2])
    positions = np.linspace(0.0, 1.0, truth.shape[3])
    early = (times >= 1.0 / 49.0) & (times <= 0.20)
    mid = (times > 0.20) & (times <= 0.60)
    outer = (positions >= 0.80) & (positions <= 1.00)
    def rmse(error: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(error))))
    htf_error = predicted[:, 1] - truth[:, 1]
    return {
        "c3s4_htf_future_K": rmse(htf_error[:, 1:, :]),
        "c3s4_htf_entry_K": rmse(htf_error[:, 0, :]),
        "c3s4_htf_mid_all_K": rmse(htf_error[:, mid, :]),
        "c3s4_htf_mid_outer_K": rmse(htf_error[:, mid, :][:, :, outer]),
        "c3s4_htf_early_outer_K": rmse(htf_error[:, early, :][:, :, outer]),
        "c3s4_htf_mid_all_case_values_K": [
            rmse(error[mid]) for error in htf_error
        ],
        "c3s4_htf_mid_outer_case_values_K": [
            rmse(error[mid][:, outer]) for error in htf_error
        ],
        "c3s4_htf_early_outer_case_values_K": [
            rmse(error[early][:, outer]) for error in htf_error
        ],
        "time_grid": times.tolist(),
        "position_grid": positions.tolist(),
        "early_interval": [1.0 / 49.0, 0.20],
        "mid_interval": [0.20, 0.60],
        "all_radial_interval": [0.0, 1.0],
        "outer_interval": [0.80, 1.00],
    }


def _evaluate_model(model_path: Path, d: dict, rows: np.ndarray, destination: Path) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    prediction = infer(model, d)
    report = cohorts(prediction, d)
    report["localized_c3s4"] = _localized_metrics(prediction, d, rows)
    np.savez_compressed(destination / "test_predictions.npz", **prediction)
    write(destination / "evaluation.json", report)
    return report


def _aggregate(reports: list[dict]) -> dict:
    result = {}
    for run_name in RUNS:
        rows = [report[run_name] for report in reports]
        result[run_name] = {
            "fixed_three_cycle": {},
            "localized_c3s4": {},
        }
        for category in ("state", "field"):
            result[run_name]["fixed_three_cycle"][category] = {}
            first = rows[0]["fixed_three_cycle"][category]
            for key, metrics in first.items():
                result[run_name]["fixed_three_cycle"][category][key] = {
                    "case_count": metrics["case_count"],
                    **{
                        metric: {
                            "mean": float(np.mean([row["fixed_three_cycle"][category][key][metric] for row in rows])),
                            "sd": float(np.std([row["fixed_three_cycle"][category][key][metric] for row in rows], ddof=1)),
                            "seeds": list(SEEDS),
                            "values": [row["fixed_three_cycle"][category][key][metric] for row in rows],
                        }
                        for metric in metrics if metric != "case_count"
                    },
                }
        for key in (
            "c3s4_htf_future_K",
            "c3s4_htf_entry_K",
            "c3s4_htf_mid_all_K",
            "c3s4_htf_mid_outer_K",
            "c3s4_htf_early_outer_K",
        ):
            values = [row["localized_c3s4"][key] for row in rows]
            result[run_name]["localized_c3s4"][key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "seeds": list(SEEDS),
                "values": values,
            }
        for key in (
            "c3s4_htf_mid_all_case_values_K",
            "c3s4_htf_mid_outer_case_values_K",
            "c3s4_htf_early_outer_case_values_K",
        ):
            case_values = [row["localized_c3s4"][key] for row in rows]
            result[run_name]["localized_c3s4"][key] = {
                "seeds": list(SEEDS),
                "values": case_values,
            }
    return result


def _comparison(aggregate: dict) -> dict:
    reference = aggregate["composite_source"]
    candidate = aggregate["selected_mid_htf"]
    result = {}
    for key in (
        "c3s4_htf_future_K",
        "c3s4_htf_entry_K",
        "c3s4_htf_mid_all_K",
        "c3s4_htf_mid_outer_K",
        "c3s4_htf_early_outer_K",
    ):
        ref = reference["localized_c3s4"][key]["mean"]
        cand = candidate["localized_c3s4"][key]["mean"]
        result[key] = {
            "reference_mean": ref,
            "candidate_mean": cand,
            "absolute_change": cand - ref,
            "relative_change": cand / ref - 1.0 if ref else None,
            "reference_values": reference["localized_c3s4"][key]["values"],
            "candidate_values": candidate["localized_c3s4"][key]["values"],
        }
    ref_field = reference["fixed_three_cycle"]["field"]["c3s4"]["htf_K"]["mean"]
    cand_field = candidate["fixed_three_cycle"]["field"]["c3s4"]["htf_K"]["mean"]
    result["fixed_three_cycle_htf_K"] = {
        "reference_mean": ref_field,
        "candidate_mean": cand_field,
        "absolute_change": cand_field - ref_field,
        "relative_change": cand_field / ref_field - 1.0 if ref_field else None,
    }
    return result


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new matched mid-time post-selection directory")
    screen_summary_path = SCREEN_ROOT / "summary.json"
    screen_summary = json.loads(screen_summary_path.read_text(encoding="utf-8"))
    selected = screen_summary.get("gates", {}).get("selected_candidate")
    if selected != "matched_mid_htf_projection_002":
        raise ValueError(f"Matched mid-time candidate was not selected: {selected!r}")
    if screen_summary.get("candidate_promoted"):
        raise ValueError("Post-selection audit cannot consume a promoted checkpoint")
    d, provenance = data()
    rows = _fixed_three_cycle_rows(d)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_postselection_evaluation",
        "experiment": "hro_htf_mid_matched_postselection_20261128_r1",
        "runs": {name: path.relative_to(ROOT).as_posix() for name, path in RUNS.items()},
        "seeds": list(SEEDS),
        "three_cycle_case_ids": d["case_ids"][np.unique(d["field_case_index"][rows])].tolist(),
        "post_selection_evaluation": True,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "sealed_test_cases_opened": True,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "data_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "data_provenance_sha256": provenance["snapshot_sha256"],
        "screen_summary_sha256": sha(screen_summary_path),
        "source_checkpoint_sha256": {
            name: {str(seed): sha(path / f"s{seed}/model.pt") for seed in SEEDS}
            for name, path in RUNS.items()
        },
        "source_code_sha256": {
            "examples/audit_hro_htf_mid_matched_postselection.py": sha(Path(__file__)),
            "examples/formal_hierarchical.py": sha(ROOT / "examples/formal_hierarchical.py"),
            "examples/multicycle_multistep.py": sha(ROOT / "examples/multicycle_multistep.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "localized_metric": {
            "field": "c3s4",
            "channel": "HTF",
            "time_interval": [0.20, 0.60],
            "radial_interval": [0.0, 1.00],
        },
        "interpretation_limit": (
            "This is a post-selection historical replay. It is not unseen-material, "
            "independent-grid, experimental, FE, or energy-closure validation."
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    write(output / "protocol.json", protocol)
    reports = []
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            report = {"seed": seed}
            for name, root in RUNS.items():
                destination = output / name / f"s{seed}"
                destination.mkdir(parents=True)
                report[name] = _evaluate_model(root / f"s{seed}/model.pt", d, rows, destination)
            write(output / f"seed_{seed}.json", report)
            reports.append(report)
    aggregate = _aggregate(reports)
    comparison = _comparison(aggregate)
    summary = {
        "status": "completed_hro_htf_mid_matched_postselection",
        "aggregate": aggregate,
        "comparison": comparison,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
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
        "c3s4_htf_future_relative_change": comparison["fixed_three_cycle_htf_K"]["relative_change"],
        "c3s4_htf_mid_all_relative_change": comparison["c3s4_htf_mid_all_K"]["relative_change"],
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    torch.set_num_threads(1)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    d, provenance = data()
    rows = _fixed_three_cycle_rows(d)
    if protocol["data_snapshot_sha256"] != sha(ROOT / "data/historical12_state.npz"):
        raise ValueError("Historical data snapshot changed")
    if protocol["data_provenance_sha256"] != provenance["snapshot_sha256"]:
        raise ValueError("Historical data provenance changed")
    screen_summary_path = SCREEN_ROOT / "summary.json"
    screen_summary = json.loads(screen_summary_path.read_text(encoding="utf-8"))
    if protocol["screen_summary_sha256"] != sha(screen_summary_path):
        raise ValueError("Matched screen summary changed")
    if screen_summary.get("gates", {}).get("selected_candidate") != "matched_mid_htf_projection_002":
        raise ValueError("Matched mid-time candidate is no longer the selected branch")
    reports = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            saved = json.loads((output / f"seed_{seed}.json").read_text(encoding="utf-8"))
            report = {"seed": seed}
            for name, root in RUNS.items():
                model = HierarchicalStateOperator.load(root / f"s{seed}/model.pt")
                replay = infer(model, d)
                destination = output / name / f"s{seed}"
                with np.load(destination / "test_predictions.npz", allow_pickle=False) as archive:
                    saved_prediction = {key: archive[key] for key in archive.files}
                for key in replay:
                    np.testing.assert_array_equal(replay[key], saved_prediction[key])
                report[name] = cohorts(replay, d)
                report[name]["localized_c3s4"] = _localized_metrics(replay, d, rows)
            if report != saved:
                raise ValueError(f"Evaluation replay mismatch for seed {seed}")
            reports.append(report)
    aggregate = _aggregate(reports)
    comparison = _comparison(aggregate)
    if aggregate != summary["aggregate"] or comparison != summary["comparison"]:
        raise ValueError("Post-selection aggregate mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Post-selection audit cannot promote a checkpoint")
    return {
        "status": "verified_hro_htf_mid_matched_postselection",
        "checkpoint_replays": len(SEEDS) * len(RUNS),
        "scores_recomputed": True,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

"""Audit the protected late-HTF candidate on the historical test cohort.

This post-selection replay compares the ordinary continuation with the
selected HTF candidate, including the two fixed three-cycle cases. It performs
no training or physical-solver call. The historical test cohort is opened only
for this independent post-selection audit and never for candidate selection.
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


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_postselection_three_cycle_20261127_r1"
SEEDS = (20261121, 20261122, 20261123)
RUNS = {
    "ordinary_continuation": ROOT / "evidence/local_studies/hro_gradient_surgery_screen_20261127_r2/continuation_control",
    "selected_htf": ROOT / "evidence/local_studies/hro_htf_multiconstraint_screen_20261127_r1/htf_multi_constraint_projection_010",
}


def _aggregate(reports: list[dict]) -> dict:
    result = {}
    for run_name in RUNS:
        run_reports = [report[run_name] for report in reports]
        result[run_name] = {}
        for cohort_name in ("all_test", "fixed_three_cycle"):
            first = run_reports[0][cohort_name]
            result[run_name][cohort_name] = {}
            for category in ("state", "field"):
                result[run_name][cohort_name][category] = {}
                for key, metrics in first[category].items():
                    values = {}
                    for metric, value in metrics.items():
                        if metric == "case_count":
                            values[metric] = value
                            continue
                        samples = [item[cohort_name][category][key][metric] for item in run_reports]
                        values[metric] = {
                            "mean": float(np.mean(samples)),
                            "sd": float(np.std(samples, ddof=1)),
                            "seeds": list(SEEDS),
                            "values": samples,
                        }
                    result[run_name][cohort_name][category][key] = values
    return result


def _compare(aggregate: dict) -> dict:
    reference = aggregate["ordinary_continuation"]
    candidate = aggregate["selected_htf"]
    comparison = {}
    for cohort_name in ("all_test", "fixed_three_cycle"):
        comparison[cohort_name] = {}
        for category in ("state", "field"):
            comparison[cohort_name][category] = {}
            for key, metric_group in reference[cohort_name][category].items():
                comparison[cohort_name][category][key] = {}
                for metric, metrics in metric_group.items():
                    if metric == "case_count":
                        continue
                    ref = metrics["mean"]
                    cand = candidate[cohort_name][category][key][metric]["mean"]
                    comparison[cohort_name][category][key][metric] = {
                        "reference_mean": ref,
                        "candidate_mean": cand,
                        "absolute_change": cand - ref,
                        "relative_change": cand / ref - 1.0 if ref else None,
                        "reference_values": metrics["values"],
                        "candidate_values": candidate[cohort_name][category][key][metric]["values"],
                    }
    return comparison


def _evaluate_model(model_path: Path, data_snapshot: dict, destination: Path) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    prediction = infer(model, data_snapshot)
    report = cohorts(prediction, data_snapshot)
    np.savez_compressed(destination / "test_predictions.npz", **prediction)
    write(destination / "evaluation.json", report)
    return report


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new HTF post-selection audit directory")
    d, provenance = data()
    fixed = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    if len(fixed) != 2:
        raise ValueError("Historical three-cycle cohort changed")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_postselection_evaluation",
        "experiment": "hro_htf_postselection_three_cycle_20261127_r1",
        "runs": {name: path.relative_to(ROOT).as_posix() for name, path in RUNS.items()},
        "seeds": list(SEEDS),
        "three_cycle_case_ids": d["case_ids"][fixed].tolist(),
        "test_case_count": int(np.count_nonzero(d["split"] == "test")),
        "post_selection_evaluation": True,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "data_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "data_provenance_sha256": provenance["snapshot_sha256"],
        "source_checkpoint_sha256": {
            name: {str(seed): sha(path / f"s{seed}/model.pt") for seed in SEEDS}
            for name, path in RUNS.items()
        },
        "source_code_sha256": {
            "examples/audit_hro_htf_postselection_three_cycle.py": sha(Path(__file__)),
            "examples/formal_hierarchical.py": sha(ROOT / "examples/formal_hierarchical.py"),
            "examples/multicycle_multistep.py": sha(ROOT / "examples/multicycle_multistep.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "interpretation_limit": (
            "This historical test cohort is a post-selection audit. It is not "
            "unseen-material, independent-grid, experimental, or FE validation."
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
            row = {"seed": seed}
            for run_name, root in RUNS.items():
                destination = output / run_name / f"s{seed}"
                destination.mkdir(parents=True)
                row[run_name] = _evaluate_model(root / f"s{seed}/model.pt", d, destination)
            reports.append(row)
    aggregate = _aggregate(reports)
    summary = {
        "status": "completed_hro_htf_postselection_three_cycle_audit",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
        "per_seed": reports,
        "aggregate": aggregate,
        "comparison_selected_htf_vs_continuation": _compare(aggregate),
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
        "three_cycle_cases": int(len(fixed)),
        "total_seconds": summary["total_seconds"],
        "fresh_solver_calls": 0,
        "candidate_promoted": False,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output)
    torch.set_num_threads(1)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    d, provenance = data()
    if sha(ROOT / "data/historical12_state.npz") != protocol["data_snapshot_sha256"]:
        raise ValueError("Historical data snapshot changed")
    reports = []
    maximum = 0.0
    with threadpool_limits(limits=1):
        for seed in protocol["seeds"]:
            row = {"seed": seed}
            for run_name, root_text in protocol["runs"].items():
                root = ROOT / root_text
                destination = output / run_name / f"s{seed}"
                model = HierarchicalStateOperator.load(root / f"s{seed}/model.pt")
                replay = infer(model, d)
                with np.load(destination / "test_predictions.npz", allow_pickle=False) as z:
                    saved = {key: z[key] for key in z.files}
                for key in saved:
                    difference = float(np.max(np.abs(saved[key] - replay[key])))
                    maximum = max(maximum, difference)
                    np.testing.assert_allclose(saved[key], replay[key], rtol=0.0, atol=1e-8)
                recorded = json.loads((destination / "evaluation.json").read_text(encoding="utf-8"))
                if cohorts(saved, d) != recorded:
                    raise ValueError(f"Evaluation mismatch: {run_name}/s{seed}")
                row[run_name] = recorded
            reports.append(row)
    aggregate = _aggregate(reports)
    if aggregate != summary["aggregate"]:
        raise ValueError("Aggregate mismatch")
    if _compare(aggregate) != summary["comparison_selected_htf_vs_continuation"]:
        raise ValueError("Comparison mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Post-selection audit cannot promote a candidate")
    return {
        "status": "verified_hro_htf_postselection_three_cycle_audit",
        "checkpoints_replayed": len(RUNS) * len(protocol["seeds"]),
        "test_cases_per_checkpoint": int(np.count_nonzero(d["split"] == "test")),
        "max_replay_absolute_difference": maximum,
        "replay_absolute_tolerance": 1e-8,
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

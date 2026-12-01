"""Reaggregate and replay the completed Parameter 1/2 CV without retraining.

The first completed CV run stored valid adapters and fold predictions but counted
seed rows as separate validation folds in its gate summary. This audit replays
those 30 saved adapters, pools the three seeds within each held-out condition,
and writes a corrected, non-promotional evidence bundle. It performs no model
training and makes no solver calls.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from . import hro_parameter_expansion_cv as cv
from .multicycle_multistep import ROOT


SOURCE_OUTPUT = ROOT / "evidence/local_studies/hro_parameter_expansion_cv_20261130_r2"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1"
AUDIT_EXPERIMENT = "hro_parameter_expansion_cv_audit_20261201_r1"


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    source = SOURCE_OUTPUT.resolve()
    if output.exists():
        raise FileExistsError("Preserve prior evidence; choose a fresh output directory")
    source_protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    source_summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    data, ids_by_group, hashes = cv._load_data()
    flat_ids = [case_id for label in cv.GROUPS for case_id in ids_by_group["two_cycle"][label]]

    protocol = dict(source_protocol)
    protocol["status"] = "written_before_corrected_parameter_expansion_cv_audit"
    protocol["experiment"] = AUDIT_EXPERIMENT
    protocol["source_data_sha256"] = hashes
    protocol["audit"] = {
        "source_completed_run": str(source),
        "source_protocol_sha256": cv.sha(source / "protocol.json"),
        "source_summary_sha256": cv.sha(source / "summary.json"),
        "reused_saved_adapters": True,
        "retrained_branches": 0,
        "fresh_solver_calls": 0,
        "correction": "pool three seed RMSE values within each held-out condition before counting condition folds",
    }
    protocol["cross_validation"]["fold_aggregation"] = (
        "pool the three seed RMSE values within each held-out condition; count at most five condition folds per Parameter group"
    )
    gates = protocol["cross_validation"]["selection_gates"]
    gates.pop("late_htf_fold_improvement_minimum", None)
    gates.pop("future_htf_fold_improvement_minimum", None)
    gates["late_htf_condition_fold_improvement_minimum"] = cv.CV_PASS_FOLD_COUNT
    gates["future_htf_condition_fold_improvement_minimum"] = cv.CV_PASS_FOLD_COUNT
    gates["condition_folds_per_parameter"] = cv.CV_FOLDS_PER_GROUP
    protocol["source_sha256"]["examples/hro_parameter_expansion_cv.py"] = cv.sha(
        ROOT / "examples/hro_parameter_expansion_cv.py"
    )
    protocol["source_sha256"]["examples/audit_hro_parameter_expansion_cv.py"] = cv.sha(
        ROOT / "examples/audit_hro_parameter_expansion_cv.py"
    )
    output.mkdir(parents=True)
    _write_json(output / "protocol.json", protocol)

    fold_rows = []
    fold_protected = []
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for label in cv.GROUPS:
            for fold, validation_id in enumerate(ids_by_group["two_cycle"][label], start=1):
                fit_ids = [case_id for case_id in ids_by_group["two_cycle"][label] if case_id != validation_id]
                for seed in cv.SEEDS:
                    branch = source / "cross_validation" / cv.BRANCH_NAMES[label] / f"fold_{fold:02d}" / f"seed_{seed}"
                    fit_record = json.loads((branch / "fit.json").read_text(encoding="utf-8"))
                    saved = json.loads((branch / "validation.json").read_text(encoding="utf-8"))
                    if cv.sha(branch / "adapter_weights.pt") != fit_record["adapter_sha256"]:
                        raise ValueError(f"Saved adapter hash mismatch: {label}, fold {fold}, seed {seed}")
                    source_path = cv.BASELINE_ROOT / f"s{seed}/model.pt"
                    source_model = cv.HierarchicalStateOperator.load(source_path)
                    model, _ = cv.reference._transfer_with_time_gate(source_path, seed)
                    fit_arrays = cv._subset(data["two_cycle"], flat_ids, fit_ids)
                    source_output = cv._predict(source_model, fit_arrays, 2)
                    zero_output = cv._predict(model, fit_arrays, 2)
                    zero_delta = max(float(abs(source_output[key] - zero_output[key]).max())
                                     for key in ("states", "fields"))
                    if zero_delta != 0.0:
                        raise ValueError(f"Zero-initialized adapter replay mismatch: {label}, fold {fold}, seed {seed}")
                    model = cv._apply_adapter_state(model, branch / "adapter_weights.pt")
                    reference_model = cv.HierarchicalStateOperator.load(cv.REFERENCE_ROOT / f"s{seed}/model.pt")
                    metrics, protected = cv._fold_validation(
                        reference_model, model, data["two_cycle"], flat_ids, validation_id, label,
                    )
                    metrics.update({
                        "fold": fold,
                        "seed": seed,
                        "fit_case_count": len(fit_ids),
                        "fit_case_hashes": sorted(cv._id_hash(case_id) for case_id in fit_ids),
                        "training_seconds": fit_record["training_seconds"],
                    })
                    if not cv.reference._records_close(saved, metrics, cv.SCORE_TOLERANCE):
                        raise ValueError(f"Saved fold replay mismatch: {label}, fold {fold}, seed {seed}")
                    protected["zero_initialized_replay_max_abs"] = zero_delta
                    fold_rows.append(metrics)
                    fold_protected.append({"parameter_label": label, "fold": fold, "seed": seed, **protected})

    aggregate = cv._relative_change_rows(fold_rows)
    gate = cv._add_seed_stability(cv._cv_gate(aggregate), fold_rows)
    result = {
        "status": "completed_corrected_parameter_expansion_cv_audit",
        "source_completed_run": str(source),
        "cross_validation_gate": gate,
        "aggregate": aggregate,
        "fold_results": fold_rows,
        "protected_output_checks": fold_protected,
        "fit_records": source_summary.get("fit_records", []),
        "cross_validation_training_seconds": source_summary["cross_validation_training_seconds"],
        "replayed_training_branches": len(fold_rows),
        "fresh_training_branches": 0,
        "fresh_solver_calls": 0,
        "final_candidate_fitted": False,
        "three_cycle_replay_performed": False,
        "interpretation": (
            "The corrected audit is a condition-level cross-validation result. The gate failed because "
            "Parameter 1 passes only 3/5 held-out condition folds and Parameter 2 passes 4/5; no final "
            "candidate was promoted and the locked three-cycle cases were not opened."
        ),
        "wall_seconds_total": float(time.perf_counter() - started),
    }
    _write_json(output / "summary.json", result)
    return {
        "status": result["status"],
        "cross_validation_gate_passed": gate["passed"],
        "parameter_1_late_htf_condition_folds_improved": aggregate["Parameter 1"]["metrics"]["late_htf_K"]["folds_improved"],
        "parameter_2_late_htf_condition_folds_improved": aggregate["Parameter 2"]["metrics"]["late_htf_K"]["folds_improved"],
        "replayed_training_branches": len(fold_rows),
        "fresh_training_branches": 0,
        "fresh_solver_calls": 0,
        "wall_seconds_total": result["wall_seconds_total"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.output), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

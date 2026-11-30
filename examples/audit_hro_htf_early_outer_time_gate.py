"""Audit a time-gated blend of the saved early-outer HTF correction.

The diagnostic mixes the saved composite and early-outer predictions after
zeroing the correction at the reported entry frame. It measures whether a
simple causal time gate can retain the early-outer improvement without the
full-future and entry regressions. It performs no fitting and makes no model
promotion decision.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, data, write
from SciML.models.v12.multistep_historical import sha


EXPERIMENT_NAME = "hro_htf_early_outer_time_gate_20261130_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT_NAME
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_htf_early_outer_postselection_20261128_r1"
SEEDS = (20261121, 20261122, 20261123)
ALPHAS = (0.05, 0.10, 0.20, 0.30, 0.50)
TAUS = (0.02, 0.05, 0.10, 0.20, 1.00)


def _fixed_rows(snapshot: dict[str, np.ndarray]) -> np.ndarray:
    fixed = np.flatnonzero((snapshot["split"] == "test") & (snapshot["cycles"] == 3))
    rows = np.flatnonzero(
        np.isin(snapshot["field_case_index"], fixed)
        & (snapshot["field_cycle"] == 3)
        & (snapshot["field_stage"] == 4)
    )
    if len(fixed) != 2 or len(rows) != 2:
        raise ValueError("Historical c3s4 cohort changed")
    return rows


def _load_prediction(run: str, seed: int) -> np.ndarray:
    path = SOURCE_ROOT / run / f"s{seed}" / "test_predictions.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"state", "field"}:
            raise ValueError(f"Unexpected prediction keys in {path}")
        return {key: archive[key] for key in archive.files}["field"]


def _metrics(field: np.ndarray, truth: np.ndarray, times: np.ndarray, positions: np.ndarray) -> dict:
    error = field - truth
    early = (times >= 1.0 / 49.0) & (times <= 0.20)
    mid = (times > 0.20) & (times <= 0.60)
    outer = positions >= 0.80
    return {
        "future_K": float(np.sqrt(np.mean(error[:, 1:] ** 2))),
        "entry_K": float(np.sqrt(np.mean(error[:, 0] ** 2))),
        "early_outer_K": float(np.sqrt(np.mean(error[:, early][:, :, outer] ** 2))),
        "mid_all_K": float(np.sqrt(np.mean(error[:, mid] ** 2))),
        "mid_outer_K": float(np.sqrt(np.mean(error[:, mid][:, :, outer] ** 2))),
        "future_by_material_K": {
            "recA": float(np.sqrt(np.mean(error[0, 1:] ** 2))),
            "recAS": float(np.sqrt(np.mean(error[1, 1:] ** 2))),
        },
    }


def _rows(snapshot: dict[str, np.ndarray], rows: np.ndarray) -> list[dict]:
    return [
        {
            "case_id": str(snapshot["case_ids"][index]),
            "material": "recAS" if "_recas_" in str(snapshot["case_ids"][index]).lower() else "recA",
        }
        for index in snapshot["field_case_index"][rows]
    ]


def _evaluate(snapshot: dict[str, np.ndarray], rows: np.ndarray) -> dict:
    truth = snapshot["field_truth"][rows, 1]
    times = np.linspace(0.0, 1.0, truth.shape[1])
    positions = np.linspace(0.0, 1.0, truth.shape[2])
    records = {}
    base_records = {}
    for seed in SEEDS:
        source = _load_prediction("composite_source", seed)[rows, 1]
        selected = _load_prediction("selected_early_outer", seed)[rows, 1]
        base_records[str(seed)] = _metrics(source, truth, times, positions)
        records[str(seed)] = {}
        for tau in TAUS:
            gate = np.minimum(times / tau, 1.0)[None, :, None]
            for alpha in ALPHAS:
                name = f"alpha_{alpha:.2f}_tau_{tau:.2f}"
                blended = source + alpha * gate * (selected - source)
                records[str(seed)][name] = _metrics(blended, truth, times, positions)
    return {"base": base_records, "candidates": records}


def _aggregate(evaluation: dict) -> dict:
    aggregate = {}
    base = evaluation["base"]
    for candidate in sorted(next(iter(evaluation["candidates"].values()))):
        values = [evaluation["candidates"][str(seed)][candidate] for seed in SEEDS]
        base_values = [base[str(seed)] for seed in SEEDS]
        metrics = {}
        for key in ("future_K", "entry_K", "early_outer_K", "mid_all_K", "mid_outer_K"):
            candidate_values = [row[key] for row in values]
            reference_values = [row[key] for row in base_values]
            metrics[key] = {
                "mean": float(np.mean(candidate_values)),
                "sd": float(np.std(candidate_values, ddof=1)),
                "values": candidate_values,
                "reference_values": reference_values,
                "relative_change": float(np.mean(candidate_values) / np.mean(reference_values) - 1.0),
                "non_regressive_each_seed": bool(
                    all(candidate <= reference for candidate, reference in zip(candidate_values, reference_values))
                ),
            }
        for material in ("recA", "recAS"):
            candidate_values = [row["future_by_material_K"][material] for row in values]
            reference_values = [row["future_by_material_K"][material] for row in base_values]
            metrics[f"future_{material}_K"] = {
                "mean": float(np.mean(candidate_values)),
                "values": candidate_values,
                "reference_values": reference_values,
                "relative_change": float(np.mean(candidate_values) / np.mean(reference_values) - 1.0),
                "non_regressive_each_seed": bool(
                    all(candidate <= reference for candidate, reference in zip(candidate_values, reference_values))
                ),
            }
        metrics["hypothetical_gate"] = {
            "entry_preserved": metrics["entry_K"]["non_regressive_each_seed"],
            "future_preserved_each_seed": metrics["future_K"]["non_regressive_each_seed"],
            "material_future_preserved_each_seed": all(
                metrics[f"future_{material}_K"]["non_regressive_each_seed"]
                for material in ("recA", "recAS")
            ),
            "early_outer_improved_each_seed": all(
                candidate < reference
                for candidate, reference in zip(
                    metrics["early_outer_K"]["values"],
                    metrics["early_outer_K"]["reference_values"],
                )
            ),
        }
        aggregate[candidate] = metrics
    return aggregate


def _compute(snapshot: dict[str, np.ndarray], rows: np.ndarray) -> dict:
    evaluation = _evaluate(snapshot, rows)
    aggregate = _aggregate(evaluation)
    candidates = [
        name for name, metrics in aggregate.items()
        if all(metrics["hypothetical_gate"].values())
    ]
    return {
        "status": "completed_hro_htf_early_outer_time_gate",
        "case_rows": _rows(snapshot, rows),
        "evaluation": evaluation,
        "aggregate": aggregate,
        "hypothetical_non_regressive_candidates": candidates,
        "candidate_promoted": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "interpretation_limit": (
            "This is a prediction-space blend diagnostic. A non-regressive blend, if found, "
            "does not establish that a trained causal gate or a held-out model will match it."
        ),
    }


def _validate_inputs() -> tuple[dict, np.ndarray, dict]:
    snapshot, provenance = data()
    rows = _fixed_rows(snapshot)
    source_hashes = {}
    for run in ("composite_source", "selected_early_outer"):
        for seed in SEEDS:
            source_hashes[f"{run}/s{seed}/test_predictions.npz"] = sha(
                SOURCE_ROOT / run / f"s{seed}" / "test_predictions.npz"
            )
    return snapshot, rows, {
        "provenance": provenance["snapshot_sha256"],
        "historical": sha(ROOT / "data/historical12_state.npz"),
        "prediction_sha256": source_hashes,
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new early-outer time-gate directory")
    snapshot, rows, hashes = _validate_inputs()
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_early_outer_time_gate",
        "experiment": EXPERIMENT_NAME,
        "source_root": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "seeds": list(SEEDS),
        "alpha_grid": list(ALPHAS),
        "tau_grid": list(TAUS),
        "fixed_three_cycle_case_ids": snapshot["case_ids"][snapshot["field_case_index"][rows]].tolist(),
        "field_rows": rows.tolist(),
        "data_provenance_sha256": hashes["provenance"],
        "historical_snapshot_sha256": hashes["historical"],
        "prediction_sha256": hashes["prediction_sha256"],
        "method": "prediction-space linear residual blend with g(t)=min(t/tau,1), g(0)=0",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
        "source_code_sha256": {"examples/audit_hro_htf_early_outer_time_gate.py": sha(Path(__file__))},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    write(output / "protocol.json", protocol)
    result = _compute(snapshot, rows)
    write(output / "results.json", result)
    audit = {
        "status": result["status"],
        "protocol_sha256": sha(output / "protocol.json"),
        "results_sha256": sha(output / "results.json"),
        "candidate_count": len(ALPHAS) * len(TAUS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
    }
    write(output / "audit.json", audit)
    return verify(output)


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if protocol["source_code_sha256"]["examples/audit_hro_htf_early_outer_time_gate.py"] != sha(Path(__file__)):
        raise ValueError("Time-gate implementation changed")
    if sha(output / "protocol.json") != audit["protocol_sha256"] or sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("Time-gate artifact hash mismatch")
    snapshot, rows, hashes = _validate_inputs()
    if protocol["data_provenance_sha256"] != hashes["provenance"] or protocol["historical_snapshot_sha256"] != hashes["historical"]:
        raise ValueError("Historical input changed")
    if protocol["prediction_sha256"] != hashes["prediction_sha256"]:
        raise ValueError("Saved prediction changed")
    replay = _compute(snapshot, rows)
    if replay != saved:
        raise ValueError("Time-gate result did not reproduce exactly")
    return {
        "status": "verified_hro_htf_early_outer_time_gate",
        "candidate_count": audit["candidate_count"],
        "hypothetical_non_regressive_candidates": saved["hypothetical_non_regressive_candidates"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "candidate_promoted": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

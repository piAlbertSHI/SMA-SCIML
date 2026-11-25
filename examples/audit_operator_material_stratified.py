"""Audit existing FNO2D and graph-operator test predictions by material."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_material_stratified_20261126"
SEEDS = (20261121, 20261122, 20261123)
BRANCHES = {
    "graph_operator": ROOT / "evidence/experiments/graph_operator_confirmation_20261124",
    "fno2d": ROOT / "evidence/local_studies/fno2d_confirmation_20261124",
}


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(prediction - truth))))


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    keys = ("future_field_rmse_K", "sma_future_rmse_K", "htf_future_rmse_K", "persistence_future_field_rmse_K")
    return {
        "case_count": rows[0]["case_count"],
        **{
            key: {
                "mean": float(np.mean([row[key] for row in rows])),
                "sd": float(np.std([row[key] for row in rows], ddof=1)) if len(rows) > 1 else 0.0,
                "values": [row[key] for row in rows],
                "seeds": list(SEEDS),
            }
            for key in keys
        },
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new operator material-stratified audit directory")
    with np.load(ROOT / "data/historical12_state.npz", allow_pickle=False) as state:
        case_ids = state["case_ids"].astype(str)
        field_case_index = state["field_case_index"].astype(int)
        test_field_case_ids = case_ids[field_case_index]
    branch_rows: dict[str, object] = {}
    source_hashes: dict[str, object] = {}
    for branch, root in BRANCHES.items():
        seed_rows: dict[str, list[dict[str, object]]] = {"recA": [], "recAS": []}
        for seed in SEEDS:
            prediction_path = root / f"s{seed}" / "test_predictions.npz"
            with np.load(prediction_path, allow_pickle=False) as saved:
                prediction = saved["prediction"].astype(np.float64)
                truth = saved["truth"].astype(np.float64)
                initial = saved["initial"].astype(np.float64)
            source_hashes[f"{branch}/s{seed}/test_predictions.npz"] = sha(prediction_path)
            if prediction.shape != truth.shape or len(prediction) != len(test_field_case_ids):
                raise ValueError(f"prediction shape or case mapping mismatch: {prediction_path}")
            for material in ("recA", "recAS"):
                use = np.asarray([_material(case_id) == material for case_id in test_field_case_ids])
                future_prediction = prediction[use, :, 1:, :]
                future_truth = truth[use, :, 1:, :]
                persistence = np.broadcast_to(initial[use, :, None, :], future_truth.shape)
                seed_rows[material].append({
                    "seed": seed,
                    "case_count": int(use.sum()),
                    "future_field_rmse_K": _rmse(future_prediction, future_truth),
                    "sma_future_rmse_K": _rmse(future_prediction[:, 0], future_truth[:, 0]),
                    "htf_future_rmse_K": _rmse(future_prediction[:, 1], future_truth[:, 1]),
                    "persistence_future_field_rmse_K": _rmse(persistence, future_truth),
                })
        branch_rows[branch] = {
            "case_ids_by_material": {
                material: sorted(set(test_field_case_ids[np.asarray([_material(case_id) == material for case_id in test_field_case_ids])].tolist()))
                for material in ("recA", "recAS")
            },
            "aggregate_by_material": {material: _aggregate(rows) for material, rows in seed_rows.items()},
            "fresh_training_calls": 0,
            "fresh_solver_calls": 0,
        }
    report = {
        "status": "completed_operator_material_stratified_audit",
        "state_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "branches": branch_rows,
        "source_prediction_sha256": source_hashes,
        "scope": "Observed-entry held-out material-stratified diagnostic over the existing four-case test cohort. It does not establish unseen-material transfer or autonomous rollout accuracy.",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {"status": report["status"], "branches": list(branch_rows), "fresh_solver_calls": 0}


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    report = json.loads((Path(output).resolve() / "audit.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_operator_material_stratified_audit":
        raise ValueError("unexpected operator material status")
    if set(report["branches"]) != set(BRANCHES):
        raise ValueError("FNO2D and graph branches are both required")
    if report["fresh_training_calls"] != 0 or report["fresh_solver_calls"] != 0:
        raise ValueError("operator material audit must be read-only")
    return {"status": "verified_operator_material_stratified_audit", "branches": list(report["branches"]), "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

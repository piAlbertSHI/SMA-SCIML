"""Train and audit bidirectional material-holdout transfer on existing HRO data."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .hro_internal_validation import _case_subset, _predict, _rmse
from .hro_spatial_ablation import _train_one
from .hro_temporal_profile_ablation import BASE as TEMPORAL_BASE
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v12.learning_historical_rollout import BLOCKS
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


SEEDS = (20261121, 20261122, 20261123)
UPDATES = 120
BATCH_CASES = 2
LR = 0.0003
RAW_OUTPUT = ROOT / "evidence/experiments/hro_temporal_material_transfer_20261126_r1"
COMPACT_OUTPUT = ROOT / "evidence/local_studies/hro_material_transfer_20261126_r1"
REFERENCE_ROOT = ROOT / "evidence/experiments/hro_protected_state_confirmation_20261123"
SETTINGS = {**TEMPORAL_BASE, "late_time_weight": 0.0}


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    first = rows[0]
    result: dict[str, object] = {"case_count": first["case_count"]}
    for category in ("state", "field"):
        result[category] = {}
        for key in first[category]:
            values = [row[category][key] for row in rows]
            result[category][key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "values": values,
                "seeds": list(SEEDS),
            }
    return result


def _evaluate(model: HierarchicalStateOperator, arrays: dict[str, torch.Tensor], case_ids: list[str]) -> dict[str, object]:
    prediction = _predict(model, arrays)
    truth_states = arrays["states"].numpy()
    truth_fields = arrays["fields"].numpy()
    state = {name: _rmse(prediction["states"][:, :, sl], truth_states[:, :, sl]) for name, sl in BLOCKS.items()}
    field = {
        "sma_entry_K": _rmse(prediction["fields"][:, :, 0, 0, :], truth_fields[:, :, 0, 0, :]),
        "htf_entry_K": _rmse(prediction["fields"][:, :, 1, 0, :], truth_fields[:, :, 1, 0, :]),
        "sma_future_K": _rmse(prediction["fields"][:, :, 0, 1:, :], truth_fields[:, :, 0, 1:, :]),
        "htf_future_K": _rmse(prediction["fields"][:, :, 1, 1:, :], truth_fields[:, :, 1, 1:, :]),
    }
    field["combined_future_K"] = float(np.mean([field["sma_future_K"], field["htf_future_K"]]))
    return {"case_count": len(case_ids), "case_ids": list(case_ids), "state": state, "field": field}


def run(raw_output: Path = RAW_OUTPUT, compact_output: Path = COMPACT_OUTPUT, updates: int = UPDATES, batch_cases: int = BATCH_CASES, lr: float = LR) -> dict[str, object]:
    raw_output = Path(raw_output).resolve()
    compact_output = Path(compact_output).resolve()
    if raw_output.exists() or compact_output.exists():
        raise FileExistsError("use new material-transfer output directories")
    if updates < 1 or batch_cases < 1 or lr <= 0:
        raise ValueError("invalid fixed training budget")
    arrays, all_ids, data_hashes = training_data()
    by_material = {
        material: [case_id for case_id in all_ids if _material(case_id) == material]
        for material in ("recA", "recAS")
    }
    if any(len(case_ids) != 4 for case_ids in by_material.values()):
        raise ValueError(f"unexpected material counts: {by_material}")
    protocol = {
        "status": "written_before_material_transfer_fitting",
        "experiment": "hro_temporal_material_transfer_20261126_r1",
        "seeds": list(SEEDS),
        "updates_per_seed": updates,
        "batch_cases": batch_cases,
        "learning_rate": lr,
        "source_case_ids_by_material": by_material,
        "target_case_ids_by_material": by_material,
        "settings": SETTINGS,
        "data_sha256": data_hashes,
        "source_sha256": {
            "examples/audit_hro_material_transfer.py": sha(ROOT / "examples/audit_hro_material_transfer.py"),
            "examples/hro_spatial_ablation.py": sha(ROOT / "examples/hro_spatial_ablation.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    raw_output.mkdir(parents=True)
    write(raw_output / "protocol.json", protocol)
    lookup = {case_id: index for index, case_id in enumerate(all_ids)}
    transfer_rows: dict[str, list[dict[str, object]]] = {"recA_to_recAS": [], "recAS_to_recA": []}
    reference_rows: dict[str, list[dict[str, object]]] = {"recA_to_recAS": [], "recAS_to_recA": []}
    fit_seconds: dict[str, float] = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for source_material, target_material, direction in (
            ("recA", "recAS", "recA_to_recAS"),
            ("recAS", "recA", "recAS_to_recA"),
        ):
            fit_ids = by_material[source_material]
            target_ids = by_material[target_material]
            fit_arrays = _case_subset(arrays, all_ids, fit_ids)
            target_arrays = _case_subset(arrays, all_ids, target_ids)
            for seed in SEEDS:
                destination = raw_output / direction / f"s{seed}"
                fit = _train_one(destination, fit_arrays, fit_ids, data_hashes, f"material_transfer_{direction}", seed,
                                 updates, batch_cases, lr, settings_override=SETTINGS)
                fit_seconds[f"{direction}/s{seed}"] = fit["training_seconds"]
                model = HierarchicalStateOperator.load(destination / "model.pt")
                transfer_rows[direction].append(_evaluate(model, target_arrays, target_ids))
                reference_model = HierarchicalStateOperator.load(REFERENCE_ROOT / f"s{seed}" / "model.pt")
                reference_rows[direction].append(_evaluate(reference_model, target_arrays, target_ids))
                write(destination / "target_validation.json", transfer_rows[direction][-1])
                write(destination / "mixed_material_reference.json", reference_rows[direction][-1])
    aggregate_transfer = {direction: _aggregate(rows) for direction, rows in transfer_rows.items()}
    aggregate_reference = {direction: _aggregate(rows) for direction, rows in reference_rows.items()}
    compact = {
        "status": "completed_hro_material_transfer_audit",
        "raw_experiment": "evidence/experiments/hro_temporal_material_transfer_20261126_r1",
        "protocol_sha256": sha(raw_output / "protocol.json"),
        "data_sha256": data_hashes,
        "source_case_ids_by_material": by_material,
        "aggregate_transfer": aggregate_transfer,
        "aggregate_mixed_material_reference": aggregate_reference,
        "fit_seconds_by_run": fit_seconds,
        "total_fit_seconds": float(sum(fit_seconds.values())),
        "total_seconds": float(time.perf_counter() - started),
        "fresh_training_calls": len(SEEDS) * 2,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "interpretation": "This is a material-holdout transfer diagnostic over the eight archived HRO training cases. Each direction trains on four cases from one material and evaluates on four cases from the other material. The mixed-material reference is contextual because it was trained on both materials. The result does not establish unseen-material generalization beyond these two archived material conditions.",
    }
    compact_output.mkdir(parents=True)
    write(compact_output / "audit.json", compact)
    return {
        "status": compact["status"],
        "directions": list(aggregate_transfer),
        "fresh_training_calls": compact["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def verify(compact_output: Path = COMPACT_OUTPUT) -> dict[str, object]:
    compact_output = Path(compact_output).resolve()
    report = json.loads((compact_output / "audit.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_hro_material_transfer_audit":
        raise ValueError("unexpected material-transfer status")
    if report["fresh_training_calls"] != 6 or report["fresh_solver_calls"] != 0:
        raise ValueError("unexpected material-transfer computation count")
    if set(report["aggregate_transfer"]) != {"recA_to_recAS", "recAS_to_recA"}:
        raise ValueError("both transfer directions are required")
    return {
        "status": "verified_hro_material_transfer_audit",
        "directions": list(report["aggregate_transfer"]),
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-output", type=Path, default=RAW_OUTPUT)
    parser.add_argument("--compact-output", type=Path, default=COMPACT_OUTPUT)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--batch-cases", type=int, default=BATCH_CASES)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.compact_output) if args.verify_only else run(args.raw_output, args.compact_output, args.updates, args.batch_cases, args.lr)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

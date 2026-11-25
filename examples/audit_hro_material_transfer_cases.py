"""Decompose the material-transfer audit by case and field channel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audit_hro_material_transfer import _evaluate
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


RAW_ROOT = ROOT / "evidence/experiments/hro_temporal_material_transfer_20261126_r1"
COMPACT_ROOT = ROOT / "evidence/local_studies/hro_material_transfer_20261126_r1"
REFERENCE_ROOT = ROOT / "evidence/experiments/hro_protected_state_confirmation_20261123"
OUTPUT_ROOT = ROOT / "evidence/local_studies/hro_material_transfer_20261126_r2"
SEEDS = (20261121, 20261122, 20261123)
DIRECTIONS = ("recA_to_recAS", "recAS_to_recA")


def _mean_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "sma_future_K": float(np.mean([row["field"]["sma_future_K"] for row in rows])),
        "htf_future_K": float(np.mean([row["field"]["htf_future_K"] for row in rows])),
        "combined_future_K": float(np.mean([row["field"]["combined_future_K"] for row in rows])),
        "sma_entry_K": float(np.mean([row["field"]["sma_entry_K"] for row in rows])),
        "htf_entry_K": float(np.mean([row["field"]["htf_entry_K"] for row in rows])),
        "seed_values": [row["field"]["combined_future_K"] for row in rows],
    }


def run(raw_root: Path = RAW_ROOT, compact_root: Path = COMPACT_ROOT, output: Path = OUTPUT_ROOT) -> dict[str, object]:
    raw_root = Path(raw_root).resolve()
    compact_root = Path(compact_root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new material-transfer case audit directory")
    compact = json.loads((compact_root / "audit.json").read_text(encoding="utf-8"))
    arrays, all_ids, hashes = training_data()
    lookup = {case_id: index for index, case_id in enumerate(all_ids)}
    per_direction: dict[str, object] = {}
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for direction in DIRECTIONS:
            target_ids = compact["source_case_ids_by_material"]["recAS" if direction == "recA_to_recAS" else "recA"]
            target_arrays = {key: value[[lookup[case_id] for case_id in target_ids]] for key, value in arrays.items()}
            transfer_rows: dict[str, list[dict[str, object]]] = {case_id: [] for case_id in target_ids}
            reference_rows: dict[str, list[dict[str, object]]] = {case_id: [] for case_id in target_ids}
            for seed in SEEDS:
                transfer_model = HierarchicalStateOperator.load(raw_root / direction / f"s{seed}" / "model.pt")
                reference_model = HierarchicalStateOperator.load(REFERENCE_ROOT / f"s{seed}" / "model.pt")
                for index, case_id in enumerate(target_ids):
                    one = {key: value[index:index + 1] for key, value in target_arrays.items()}
                    transfer_rows[case_id].append(_evaluate(transfer_model, one, [case_id]))
                    reference_rows[case_id].append(_evaluate(reference_model, one, [case_id]))
            per_case = []
            for case_id in target_ids:
                transfer = _mean_rows(transfer_rows[case_id])
                reference = _mean_rows(reference_rows[case_id])
                per_case.append({
                    "case_id": case_id,
                    "transfer": transfer,
                    "mixed_material_reference": reference,
                    "combined_future_regression_fraction": float(transfer["combined_future_K"] / reference["combined_future_K"] - 1.0),
                })
            per_case.sort(key=lambda row: row["combined_future_regression_fraction"], reverse=True)
            per_direction[direction] = {
                "target_case_ids": target_ids,
                "per_case": per_case,
                "worst_case": per_case[0],
            }
    report = {
        "status": "completed_hro_material_transfer_case_diagnostic",
        "source_transfer_protocol_sha256": sha(raw_root / "protocol.json"),
        "source_transfer_audit_sha256": sha(compact_root / "audit.json"),
        "data_sha256": hashes,
        "directions": per_direction,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "The case decomposition identifies where each directional material-holdout error concentrates. It uses the same six transfer checkpoints and the same mixed-material reference checkpoints from the preceding audit. It is diagnostic evidence, not a new material-generalization claim.",
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "directions": list(per_direction),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = OUTPUT_ROOT) -> dict[str, object]:
    report = json.loads((Path(output).resolve() / "audit.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_hro_material_transfer_case_diagnostic":
        raise ValueError("unexpected material-transfer case status")
    if set(report["directions"]) != set(DIRECTIONS):
        raise ValueError("both material-transfer directions are required")
    if report["fresh_training_calls"] != 0 or report["fresh_solver_calls"] != 0:
        raise ValueError("case diagnostic must not train or call the solver")
    return {"status": "verified_hro_material_transfer_case_diagnostic", "directions": list(report["directions"]), "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--compact-root", type=Path, default=COMPACT_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.raw_root, args.compact_root, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

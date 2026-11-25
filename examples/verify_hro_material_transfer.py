"""Replay all material-transfer checkpoints and validate the compact audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from .audit_hro_material_transfer import _aggregate, _evaluate
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


RAW_ROOT = ROOT / "evidence/experiments/hro_temporal_material_transfer_20261126_r1"
COMPACT_ROOT = ROOT / "evidence/local_studies/hro_material_transfer_20261126_r1"
REFERENCE_ROOT = ROOT / "evidence/experiments/hro_protected_state_confirmation_20261123"
DEFAULT_OUTPUT = COMPACT_ROOT / "replay.json"
SEEDS = (20261121, 20261122, 20261123)
DIRECTIONS = ("recA_to_recAS", "recAS_to_recA")


def run(raw_root: Path = RAW_ROOT, compact_root: Path = COMPACT_ROOT, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    raw_root = Path(raw_root).resolve()
    compact_root = Path(compact_root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new material-transfer replay file")
    compact = json.loads((compact_root / "audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((raw_root / "protocol.json").read_text(encoding="utf-8"))
    arrays, all_ids, hashes = training_data()
    if hashes != protocol["data_sha256"] or hashes != compact["data_sha256"]:
        raise ValueError("material-transfer data checksum changed")
    lookup = {case_id: index for index, case_id in enumerate(all_ids)}
    transfer_rows = {direction: [] for direction in DIRECTIONS}
    reference_rows = {direction: [] for direction in DIRECTIONS}
    checkpoint_replays = 0
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for direction in DIRECTIONS:
            target_material = "recAS" if direction == "recA_to_recAS" else "recA"
            target_ids = protocol["target_case_ids_by_material"][target_material]
            target_arrays = {key: value[[lookup[case_id] for case_id in target_ids]] for key, value in arrays.items()}
            for seed in SEEDS:
                transfer_model = HierarchicalStateOperator.load(raw_root / direction / f"s{seed}" / "model.pt")
                transfer_replay = _evaluate(transfer_model, target_arrays, target_ids)
                transfer_saved = json.loads((raw_root / direction / f"s{seed}" / "target_validation.json").read_text(encoding="utf-8"))
                if transfer_replay != transfer_saved:
                    raise ValueError(f"transfer replay mismatch: {direction}/s{seed}")
                reference_model = HierarchicalStateOperator.load(REFERENCE_ROOT / f"s{seed}" / "model.pt")
                reference_replay = _evaluate(reference_model, target_arrays, target_ids)
                reference_saved = json.loads((raw_root / direction / f"s{seed}" / "mixed_material_reference.json").read_text(encoding="utf-8"))
                if reference_replay != reference_saved:
                    raise ValueError(f"reference replay mismatch: {direction}/s{seed}")
                transfer_rows[direction].append(transfer_replay)
                reference_rows[direction].append(reference_replay)
                checkpoint_replays += 2
    if {direction: _aggregate(rows) for direction, rows in transfer_rows.items()} != compact["aggregate_transfer"]:
        raise ValueError("aggregate transfer mismatch")
    if {direction: _aggregate(rows) for direction, rows in reference_rows.items()} != compact["aggregate_mixed_material_reference"]:
        raise ValueError("aggregate reference mismatch")
    report = {
        "status": "verified_hro_material_transfer_replay",
        "raw_protocol_sha256": sha(raw_root / "protocol.json"),
        "compact_audit_sha256": sha(compact_root / "audit.json"),
        "checkpoint_replays": checkpoint_replays,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output, report)
    return report


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    report = json.loads(Path(output).resolve().read_text(encoding="utf-8"))
    if report["status"] != "verified_hro_material_transfer_replay":
        raise ValueError("unexpected material-transfer replay status")
    if report["checkpoint_replays"] != 12 or report["fresh_training_calls"] != 0 or report["fresh_solver_calls"] != 0:
        raise ValueError("unexpected material-transfer replay counts")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--compact-root", type=Path, default=COMPACT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.raw_root, args.compact_root, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

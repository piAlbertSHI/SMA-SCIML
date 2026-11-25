"""Repair and verify the deterministic aggregation of a failed HRO screen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from .hro_internal_validation import _case_subset
from .hro_temporal_profile_ablation import _aggregate_temporal, _gate, _score, _temporal_score
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_temporal_material_balanced_20261126_r1"
DEFAULT_REFERENCE = ROOT / "evidence/experiments/hro_temporal_profile_screening_20261126_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_material_balanced_late_screen_20261126_r1"


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _replay_rows(root: Path, candidates: list[str], seeds: list[int], validation_arrays: dict[str, object], validation_ids: list[str]) -> dict[str, list[dict[str, object]]]:
    rows = {candidate: [] for candidate in candidates}
    for candidate in candidates:
        for seed in seeds:
            destination = root / candidate / f"s{seed}"
            model = HierarchicalStateOperator.load(destination / "model.pt")
            saved = _load(destination / "validation.json")
            replay = {
                "base": _score(model, validation_arrays, validation_ids),
                "temporal": _temporal_score(model, validation_arrays),
            }
            if replay != saved:
                raise ValueError(f"validation replay mismatch: {destination}")
            training_protocol = _load(destination / "protocol.json")
            if training_protocol["training_case_ids"] != _load(root / "protocol.json")["fit_case_ids"]:
                raise ValueError(f"training split mismatch: {destination}")
            if training_protocol["updates"] != _load(root / "protocol.json")["updates_per_seed"]:
                raise ValueError(f"update budget mismatch: {destination}")
            if len(_load(destination / "history.json")) != training_protocol["updates"]:
                raise ValueError(f"history length mismatch: {destination}")
            rows[candidate].append(replay)
    return rows


def run(source: Path = DEFAULT_SOURCE, reference: Path = DEFAULT_REFERENCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    reference = Path(reference).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new repaired material-balanced screen directory")
    source_protocol = _load(source / "protocol.json")
    reference_protocol = _load(reference / "protocol.json")
    if source_protocol["data_sha256"] != reference_protocol["data_sha256"]:
        raise ValueError("source and reference data hashes differ")
    if source_protocol["fit_case_ids"] != reference_protocol["fit_case_ids"] or source_protocol["validation_case_ids"] != reference_protocol["validation_case_ids"]:
        raise ValueError("source and reference split differ")
    arrays, all_ids, hashes = training_data()
    if hashes != source_protocol["data_sha256"]:
        raise ValueError("training snapshot checksum changed")
    validation_arrays = _case_subset(arrays, all_ids, source_protocol["validation_case_ids"])
    seeds = list(source_protocol["seeds"])
    candidates = list(source_protocol["candidates"])
    with threadpool_limits(limits=1):
        rows = _replay_rows(reference, ["protected_state_control"], seeds, validation_arrays, source_protocol["validation_case_ids"])
        rows.update(_replay_rows(source, candidates, seeds, validation_arrays, source_protocol["validation_case_ids"]))
    aggregate = _aggregate_temporal(rows, seeds)
    gates = _gate(aggregate)
    report = {
        "status": "verified_hro_material_balanced_late_profile_screening",
        "source_run_status": "failed_at_aggregation_due_to_missing_reference_candidate_key",
        "source_run_exit_code": 1,
        "source_experiment": "evidence/experiments/hro_temporal_material_balanced_20261126_r1",
        "source_protocol_sha256": sha(source / "protocol.json"),
        "reference_experiment": "evidence/experiments/hro_temporal_profile_screening_20261126_r1",
        "reference_protocol_sha256": sha(reference / "protocol.json"),
        "data_sha256": hashes,
        "fit_case_ids": source_protocol["fit_case_ids"],
        "validation_case_ids": source_protocol["validation_case_ids"],
        "seeds": seeds,
        "updates_per_seed": source_protocol["updates_per_seed"],
        "batch_cases": source_protocol["batch_cases"],
        "learning_rate": source_protocol["learning_rate"],
        "candidates": source_protocol["candidates"],
        "aggregate": aggregate,
        "gates": gates,
        "checkpoint_replays": len(seeds) * (len(candidates) + 1),
        "scores_recomputed": True,
        "fresh_training_calls": len(seeds) * len(candidates),
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "interpretation": "The original run trained all nine candidate checkpoints but failed only when the shared gate looked for a protected_state_control key absent from the material-balanced candidate set. This audit binds the candidates to the same-data control checkpoints, recomputes validation scores and applies the unchanged strict gates. No checkpoint is promoted unless every material and entry/state gate passes.",
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "selected_candidate": gates["selected_candidate"],
        "checkpoint_replays": report["checkpoint_replays"],
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    report = _load(Path(output).resolve() / "audit.json")
    if report["status"] != "verified_hro_material_balanced_late_profile_screening":
        raise ValueError("unexpected repaired screen status")
    if report["source_run_exit_code"] != 1 or report["scores_recomputed"] is not True:
        raise ValueError("repair provenance is incomplete")
    if report["fresh_solver_calls"] != 0 or report["fresh_training_calls"] != 9:
        raise ValueError("unexpected computation counts in repaired screen")
    return {
        "status": "verified_hro_material_balanced_late_profile_repair",
        "selected_candidate": report["gates"]["selected_candidate"],
        "checkpoint_replays": report["checkpoint_replays"],
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.reference, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

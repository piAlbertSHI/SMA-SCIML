"""Audit the confirmed time-gated residual on the held-out three-cycle cohort.

This is a descriptive post-selection replay. It loads the confirmed HRO
checkpoints and the matched protected-state reference checkpoints, then scores
the archived test cohort without training or physical-solver calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import aggregate, cohorts, data, infer
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


SEEDS = (20261121, 20261122, 20261123)
DEFAULT_RESIDUAL = ROOT / "evidence/experiments/hro_time_residual_confirmation_20261130_r1"
DEFAULT_REFERENCE = ROOT / "evidence/experiments/hro_protected_state_confirmation_20261123"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_time_residual_confirmation_postselection_20261130_r1"
PUBLIC_LABELS = {
    "protected_state_reference": "Reference HRO",
    "fluid_time_residual_025": "Time-gated HTF residual",
}
EXPECTED_TEST_IDS = sorted(
    [
        "confirm_temporal12_02_confirm50_reca_024_r35_t175_p0756_v0981_t2p4_1c_2c",
        "confirm_temporal12_06_confirm50_reca_011_r38_t190_p0972_v1230_t2p4_1c_3c",
        "confirm_temporal12_10_confirm50_recas_047_r40_t200_p1584_v1019_t2p4_1c_2c",
        "confirm_temporal12_12_confirm50_recas_031_r38_t190_p1752_v1230_t2p4_1c_3c",
    ]
)


def _checkpoint_sources(residual: Path, reference: Path) -> dict[str, Path]:
    return {
        "protected_state_reference": reference,
        "fluid_time_residual_025": residual,
    }


def _score_source(source: Path, d: dict[str, np.ndarray], seed: int) -> dict[str, object]:
    checkpoint = source / f"s{seed}" / "model.pt"
    prediction = infer(HierarchicalStateOperator.load(checkpoint), d)
    return {
        "seed": seed,
        "checkpoint_sha256": sha(checkpoint),
        **cohorts(prediction, d),
    }


def run(
    residual_source: Path = DEFAULT_RESIDUAL,
    reference_source: Path = DEFAULT_REFERENCE,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, object]:
    output = Path(output).resolve()
    residual_source = Path(residual_source).resolve()
    reference_source = Path(reference_source).resolve()
    if output.exists():
        raise FileExistsError("use a new confirmation post-selection audit directory")

    d, provenance = data()
    test_ids = sorted(d["case_ids"][d["split"] == "test"].tolist())
    if test_ids != EXPECTED_TEST_IDS:
        raise ValueError("sealed test cohort changed")

    sources = _checkpoint_sources(residual_source, reference_source)
    for name, source in sources.items():
        if not (source / "summary.json").is_file():
            raise FileNotFoundError(f"missing source summary for {name}: {source}")
        for seed in SEEDS:
            if not (source / f"s{seed}" / "model.pt").is_file():
                raise FileNotFoundError(f"missing checkpoint for {name}, seed {seed}")

    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_postselection_inference",
        "experiment": "hro_time_residual_confirmation_postselection_20261130_r1",
        "public_candidate_labels": PUBLIC_LABELS,
        "sources": {
            name: {
                "path": str(source.relative_to(ROOT)).replace("\\", "/"),
                "summary_sha256": sha(source / "summary.json"),
            }
            for name, source in sources.items()
        },
        "data_snapshot_sha256": provenance["snapshot_sha256"],
        "sealed_test_case_ids": test_ids,
        "seeds": list(SEEDS),
        "selection_boundary": (
            "The residual checkpoint was selected by the fixed three-seed internal "
            "confirmation before this descriptive held-out replay."
        ),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)

    by_candidate: dict[str, list[dict[str, object]]] = {}
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for candidate, source in sources.items():
            rows = []
            for seed in SEEDS:
                row = _score_source(source, d, seed)
                write(output / f"{candidate}_s{seed}.json", row)
                rows.append(row)
            by_candidate[candidate] = rows

    summary = {
        "status": "completed_hro_time_residual_confirmation_postselection_audit",
        "public_candidate_labels": PUBLIC_LABELS,
        "selection_boundary": protocol["selection_boundary"],
        "sealed_test_case_ids": test_ids,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "candidates": {
            candidate: {
                "label": PUBLIC_LABELS[candidate],
                "aggregate": aggregate(rows, SEEDS),
            }
            for candidate, rows in by_candidate.items()
        },
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "candidate_count": len(by_candidate),
        "seed_count": len(SEEDS),
        "sealed_test_cases": len(test_ids),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"artifact hash mismatch: {relative}")

    d, provenance = data()
    if provenance["snapshot_sha256"] != protocol["data_snapshot_sha256"]:
        raise ValueError("historical data snapshot changed")
    test_ids = sorted(d["case_ids"][d["split"] == "test"].tolist())
    if test_ids != protocol["sealed_test_case_ids"]:
        raise ValueError("sealed test cohort changed")

    sources = {
        name: ROOT / details["path"]
        for name, details in protocol["sources"].items()
    }
    replayed = {}
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for candidate, source in sources.items():
            rows = []
            for seed in protocol["seeds"]:
                row = _score_source(source, d, seed)
                saved = json.loads((output / f"{candidate}_s{seed}.json").read_text(encoding="utf-8"))
                if row != saved:
                    raise ValueError(f"replay mismatch: {candidate}, seed {seed}")
                rows.append(row)
            replayed[candidate] = rows

    expected_candidates = {
        candidate: {
            "label": PUBLIC_LABELS[candidate],
            "aggregate": aggregate(rows, protocol["seeds"]),
        }
        for candidate, rows in replayed.items()
    }
    if expected_candidates != summary["candidates"]:
        raise ValueError("aggregate replay mismatch")
    if summary["fresh_training_calls"] != 0 or summary["fresh_solver_calls"] != 0:
        raise ValueError("unexpected training or solver call count")
    return {
        "status": "verified_hro_time_residual_confirmation_postselection_audit",
        "candidate_count": len(replayed),
        "checkpoint_replays": len(protocol["seeds"]) * len(replayed),
        "sealed_test_cases": len(protocol["sealed_test_case_ids"]),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual-source", type=Path, default=DEFAULT_RESIDUAL)
    parser.add_argument("--reference-source", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = (
        verify(args.output)
        if args.verify_only
        else run(args.residual_source, args.reference_source, args.output)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

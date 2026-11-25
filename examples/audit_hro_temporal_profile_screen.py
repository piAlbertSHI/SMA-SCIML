"""Package the HRO late-time profile screen without copying large checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_temporal_profile_screening_20261126_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_temporal_profile_screening_20261126_r1"


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new compact temporal-profile evidence directory")
    summary_path = source / "summary.json"
    protocol_path = source / "protocol.json"
    summary = _load(summary_path)
    protocol = _load(protocol_path)
    if summary.get("status") != "completed_hro_temporal_profile_screening":
        raise ValueError("unexpected temporal-profile summary status")
    if protocol.get("status") != "written_before_fitting":
        raise ValueError("unexpected temporal-profile protocol status")
    report = {
        "status": summary["status"],
        "source_experiment": "evidence/experiments/hro_temporal_profile_screening_20261126_r1",
        "source_summary_sha256": sha(summary_path),
        "source_protocol_sha256": sha(protocol_path),
        "source_checkpoint_count": sum(1 for path in source.rglob("model.pt")),
        "source_bytes": sum(path.stat().st_size for path in source.rglob("*") if path.is_file()),
        "checkpoint_packaged": False,
        "data_sha256": protocol["data_sha256"],
        "fit_case_ids": protocol["fit_case_ids"],
        "validation_case_ids": protocol["validation_case_ids"],
        "seeds": protocol["seeds"],
        "updates_per_seed": protocol["updates_per_seed"],
        "batch_cases": protocol["batch_cases"],
        "learning_rate": protocol["learning_rate"],
        "candidates": protocol["candidates"],
        "aggregate": summary["aggregate"],
        "gates": summary["gates"],
        "fit_seconds_by_run": summary["fit_seconds_by_run"],
        "total_fit_seconds": summary["total_fit_seconds"],
        "total_seconds": summary["total_seconds"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": summary["sealed_test_cases_opened"],
        "interpretation": "Global late-time weighting reduced late SMA error but failed the material-stratified future-field gate because recA regressed. The protected-state default remains unchanged. The large source checkpoints remain local and are identified by immutable source hashes.",
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "selected_candidate": report["gates"]["selected_candidate"],
        "candidate_count": len(report["candidates"]),
        "source_checkpoint_count": report["source_checkpoint_count"],
        "fresh_solver_calls": 0,
    }


def verify(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    report = _load(output / "audit.json")
    if report["source_summary_sha256"] != sha(source / "summary.json"):
        raise ValueError("temporal-profile summary checksum changed")
    if report["source_protocol_sha256"] != sha(source / "protocol.json"):
        raise ValueError("temporal-profile protocol checksum changed")
    if report["status"] != "completed_hro_temporal_profile_screening":
        raise ValueError("unexpected compact temporal-profile status")
    if report["fresh_training_calls"] != 0 or report["fresh_solver_calls"] != 0:
        raise ValueError("unexpected fresh computation in compact temporal-profile evidence")
    return {
        "status": "verified_hro_temporal_profile_compact_evidence",
        "selected_candidate": report["gates"]["selected_candidate"],
        "candidate_count": len(report["candidates"]),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.source, args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

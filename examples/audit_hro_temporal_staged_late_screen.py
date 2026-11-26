"""Verify saved staged late-time HRO screens without refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .hro_temporal_profile_ablation import verify as verify_temporal_screen
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_RUNS = (
    ROOT / "evidence/experiments/hro_temporal_staged_late_profile_20261127_r1",
    ROOT / "evidence/experiments/hro_temporal_staged_late_profile_20261127_r2",
    ROOT / "evidence/experiments/hro_temporal_staged_late_profile_20261127_r3",
    ROOT / "evidence/experiments/hro_temporal_staged_late_profile_20261127_r4",
)
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_temporal_staged_late_screen_20261127_r1"


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def run(runs: tuple[Path, ...] = DEFAULT_RUNS, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new staged late-time audit directory")
    records = []
    for run_path in runs:
        run_path = Path(run_path).resolve()
        verification = verify_temporal_screen(run_path)
        protocol = _load(run_path / "protocol.json")
        summary = _load(run_path / "summary.json")
        records.append({
            "run": str(run_path.relative_to(ROOT)).replace("\\", "/"),
            "protocol_sha256": sha(run_path / "protocol.json"),
            "summary_sha256": sha(run_path / "summary.json"),
            "verification": verification,
            "status": summary["status"],
            "selected_candidate": summary["gates"]["selected_candidate"],
            "candidate_gates": summary["gates"]["candidates"],
            "candidate_names": list(protocol["candidates"]),
            "fresh_training_calls": len(protocol["candidates"]) * len(protocol["seeds"]),
            "fresh_solver_calls": int(summary.get("fresh_solver_calls", 0)),
            "updates_per_seed": protocol["updates_per_seed"],
            "seeds": protocol["seeds"],
        })
    report = {
        "status": "verified_hro_temporal_staged_late_screen",
        "runs": records,
        "fresh_training_calls": sum(record["fresh_training_calls"] for record in records),
        "fresh_solver_calls": sum(record["fresh_solver_calls"] for record in records),
        "sealed_test_cases_opened": False,
        "selection_boundary": "Staged candidates remain exploratory one-seed screens below the three-seed promotion boundary.",
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "run_count": len(records),
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": report["fresh_solver_calls"],
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    report = _load(output / "audit.json")
    if report["status"] != "verified_hro_temporal_staged_late_screen":
        raise ValueError("Unexpected staged late-time audit status")
    if report["fresh_solver_calls"] != 0 or report["sealed_test_cases_opened"] is not False:
        raise ValueError("Staged late-time audit provenance is incomplete")
    for record in report["runs"]:
        run_path = ROOT / record["run"]
        verification = verify_temporal_screen(run_path)
        protocol = _load(run_path / "protocol.json")
        summary = _load(run_path / "summary.json")
        if verification != record["verification"]:
            raise ValueError(f"Verification record changed for {record['run']}")
        if sha(run_path / "protocol.json") != record["protocol_sha256"] or sha(run_path / "summary.json") != record["summary_sha256"]:
            raise ValueError(f"Source run changed for {record['run']}")
        if summary["gates"]["selected_candidate"] != record["selected_candidate"]:
            raise ValueError(f"Selection record changed for {record['run']}")
        if list(protocol["candidates"]) != record["candidate_names"]:
            raise ValueError(f"Candidate record changed for {record['run']}")
    return {
        "status": "verified_hro_temporal_staged_late_screen",
        "run_count": len(report["runs"]),
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(output=args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

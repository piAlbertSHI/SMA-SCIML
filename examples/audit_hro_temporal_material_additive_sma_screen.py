"""Verify the additive late-SMA screen and bind its selection record."""

import argparse
import json
from pathlib import Path

from .hro_temporal_profile_ablation import verify as verify_screen
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


EXPERIMENT_NAME = "hro_temporal_material_additive_sma_screen_20261127_r1"
DEFAULT_RUN = ROOT / "evidence/experiments" / EXPERIMENT_NAME
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT_NAME


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics(aggregate: dict) -> dict:
    result = {}
    for candidate, values in aggregate.items():
        result[candidate] = {
            "late_sma_rmse_K": values["temporal"]["sma_late_K"]["mean"],
            "sma_entry_rmse_K": values["field"]["sma_entry_K"]["mean"],
            "htf_entry_rmse_K": values["field"]["htf_entry_K"]["mean"],
            "recA_combined_future_rmse_K": values["per_material"]["recA"]["combined_future_K"]["mean"],
            "recAS_combined_future_rmse_K": values["per_material"]["recAS"]["combined_future_K"]["mean"],
        }
    return result


def run(run_path: Path = DEFAULT_RUN, output: Path = DEFAULT_OUTPUT) -> dict:
    run_path = Path(run_path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new additive late-SMA audit directory")

    verification = verify_screen(run_path)
    protocol = _load(run_path / "protocol.json")
    summary = _load(run_path / "summary.json")
    source_hashes = protocol["source_sha256"]
    for relative, expected in source_hashes.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Experiment source changed: {relative}")
    if protocol["sealed_test_cases_opened"] or summary["fresh_solver_calls"] != 0:
        raise ValueError("Experiment provenance violates the no-solver/no-sealed-test contract")

    report = {
        "status": "verified_hro_temporal_material_additive_sma_screen",
        "run": str(run_path.relative_to(ROOT)).replace("\\", "/"),
        "protocol_sha256": sha(run_path / "protocol.json"),
        "summary_sha256": sha(run_path / "summary.json"),
        "audit_source_sha256": sha(Path(__file__)),
        "experiment_source_sha256": source_hashes,
        "verification": verification,
        "selected_candidate": summary["gates"]["selected_candidate"],
        "candidate_promoted": summary["gates"]["selected_candidate"] is not None,
        "candidate_gates": summary["gates"]["candidates"],
        "candidate_metrics": _metrics(summary["aggregate"]),
        "candidate_names": list(protocol["candidates"]),
        "fresh_training_calls": len(protocol["candidates"]) * len(protocol["seeds"]),
        "updates_per_seed": protocol["updates_per_seed"],
        "seeds": protocol["seeds"],
        "fit_case_ids": protocol["fit_case_ids"],
        "validation_case_ids": protocol["validation_case_ids"],
        "fresh_solver_calls": int(summary.get("fresh_solver_calls", 0)),
        "sealed_test_cases_opened": bool(protocol["sealed_test_cases_opened"]),
        "validation_scope": "Two internal held-out cases from the two-cycle dataset; not a third-cycle evaluation.",
        "decision_boundary": (
            "Promotion requires state, both entry channels, both material field metrics, "
            "late-SMA improvement, and seed-wise late-SMA non-regression."
        ),
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "selected_candidate": report["selected_candidate"],
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": report["fresh_solver_calls"],
        "candidate_promoted": report["candidate_promoted"],
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    report = _load(output / "audit.json")
    if report["status"] != "verified_hro_temporal_material_additive_sma_screen":
        raise ValueError("Unexpected additive late-SMA audit status")
    run_path = ROOT / report["run"]
    if sha(Path(__file__)) != report["audit_source_sha256"]:
        raise ValueError("Audit implementation changed")
    if sha(run_path / "protocol.json") != report["protocol_sha256"] or sha(run_path / "summary.json") != report["summary_sha256"]:
        raise ValueError("Source additive late-SMA run changed")
    protocol = _load(run_path / "protocol.json")
    for relative, expected in report["experiment_source_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Experiment source changed: {relative}")
    verification = verify_screen(run_path)
    if verification != report["verification"]:
        raise ValueError("Saved checkpoint replay verification changed")
    summary = _load(run_path / "summary.json")
    if summary["gates"]["selected_candidate"] != report["selected_candidate"]:
        raise ValueError("Candidate selection changed")
    if list(protocol["candidates"]) != report["candidate_names"]:
        raise ValueError("Candidate list changed")
    if _metrics(summary["aggregate"]) != report["candidate_metrics"]:
        raise ValueError("Saved candidate metrics changed")
    if report["fresh_solver_calls"] != 0 or report["sealed_test_cases_opened"]:
        raise ValueError("Audit provenance is incomplete")
    return {
        "status": report["status"],
        "selected_candidate": report["selected_candidate"],
        "candidate_promoted": report["candidate_promoted"],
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

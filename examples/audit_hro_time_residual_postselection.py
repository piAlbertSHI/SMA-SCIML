"""Audit the time-gated HTF residual screen checkpoint on the sealed cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import aggregate, cohorts, data, infer
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_time_residual_screen_20261126"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_time_residual_postselection_20261126"
SEED = 20261121
CANDIDATES = ("protected_state_control", "fluid_time_residual_025")


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new time-residual post-selection audit directory")
    d, provenance = data()
    test_ids = sorted(d["case_ids"][d["split"] == "test"].tolist())
    expected = sorted([
        "confirm_temporal12_02_confirm50_reca_024_r35_t175_p0756_v0981_t2p4_1c_2c",
        "confirm_temporal12_06_confirm50_reca_011_r38_t190_p0972_v1230_t2p4_1c_3c",
        "confirm_temporal12_10_confirm50_recas_047_r40_t200_p1584_v1019_t2p4_1c_2c",
        "confirm_temporal12_12_confirm50_recas_031_r38_t190_p1752_v1230_t2p4_1c_3c",
    ])
    if test_ids != expected:
        raise ValueError("sealed test cohort changed")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_postselection_inference",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source / "summary.json"),
        "data_snapshot_sha256": provenance["snapshot_sha256"],
        "sealed_test_case_ids": test_ids,
        "candidates": list(CANDIDATES),
        "seed": SEED,
        "selection_boundary": "The time-gated residual candidate was selected by the single-seed internal screen before this descriptive audit",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    reports = []
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for candidate in CANDIDATES:
            checkpoint = source / candidate / f"s{SEED}" / "model.pt"
            report = {
                "candidate": candidate,
                "seed": SEED,
                "checkpoint_sha256": sha(checkpoint),
                **cohorts(infer(HierarchicalStateOperator.load(checkpoint), d), d),
            }
            write(output / f"{candidate}.json", report)
            reports.append(report)
    result = {
        "status": "completed_hro_time_residual_postselection_audit",
        "selection_boundary": protocol["selection_boundary"],
        "sealed_test_case_ids": test_ids,
        "reports": reports,
        "aggregate": aggregate(reports, [SEED]),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", result)
    return {
        "status": result["status"],
        "candidate_count": len(CANDIDATES),
        "sealed_test_cases": len(test_ids),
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
    reports = []
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for candidate in protocol["candidates"]:
            checkpoint = ROOT / protocol["source"] / candidate / f"s{protocol['seed']}" / "model.pt"
            replay = {
                "candidate": candidate,
                "seed": protocol["seed"],
                "checkpoint_sha256": sha(checkpoint),
                **cohorts(infer(HierarchicalStateOperator.load(checkpoint), d), d),
            }
            saved = json.loads((output / f"{candidate}.json").read_text(encoding="utf-8"))
            if replay != saved:
                raise ValueError(f"replay mismatch: {candidate}")
            reports.append(replay)
    if reports != summary["reports"] or aggregate(reports, [protocol["seed"]]) != summary["aggregate"]:
        raise ValueError("aggregate replay mismatch")
    return {
        "status": "verified_hro_time_residual_postselection_audit",
        "checkpoint_replays": len(reports),
        "sealed_test_cases": len(protocol["sealed_test_case_ids"]),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

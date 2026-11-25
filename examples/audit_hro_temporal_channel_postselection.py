"""Audit the selected late-time SMA profile on the sealed historical cohort.

The candidate was selected on the fixed internal 6/2 split before this audit.
This script only replays the saved three-seed checkpoints on the four sealed
test cases.  The scores are descriptive post-selection evidence and cannot
change the candidate choice.
"""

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


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_temporal_channel_confirmation_20261123"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_temporal_channel_postselection_20261125"


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new temporal-channel post-selection audit directory")
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    source_summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    selected = source_summary["selected_candidate"]
    if selected != "protected_state_sma_late_small":
        raise ValueError("The expected post-selection candidate is unavailable")
    d, provenance = data()
    test_ids = sorted(d["case_ids"][d["split"] == "test"].tolist())
    expected_test = sorted([
        "confirm_temporal12_02_confirm50_reca_024_r35_t175_p0756_v0981_t2p4_1c_2c",
        "confirm_temporal12_06_confirm50_reca_011_r38_t190_p0972_v1230_t2p4_1c_3c",
        "confirm_temporal12_10_confirm50_recas_047_r40_t200_p1584_v1019_t2p4_1c_2c",
        "confirm_temporal12_12_confirm50_recas_031_r38_t190_p1752_v1230_t2p4_1c_3c",
    ])
    if test_ids != expected_test:
        raise ValueError("Sealed test cohort changed")
    output.mkdir(parents=True)
    audit_protocol = {
        "status": "written_before_postselection_inference",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source / "summary.json"),
        "data_snapshot_sha256": provenance["snapshot_sha256"],
        "sealed_test_case_ids": test_ids,
        "selected_candidate": selected,
        "selection_boundary": "The SMA late-time candidate was fixed by the internal 6/2 gate before this test-cohort audit",
        "seeds": list(protocol["seeds"]),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", audit_protocol)

    reports = []
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for seed in protocol["seeds"]:
            checkpoint = source / f"s{seed}" / "model.pt"
            model = HierarchicalStateOperator.load(checkpoint)
            report = {
                "seed": seed,
                "checkpoint_sha256": sha(checkpoint),
                **cohorts(infer(model, d), d),
            }
            write(output / f"s{seed}.json", report)
            reports.append(report)

    result = {
        "status": "completed_hro_temporal_channel_postselection_audit",
        "selection_boundary": audit_protocol["selection_boundary"],
        "selected_candidate": selected,
        "sealed_test_case_ids": test_ids,
        "reports": reports,
        "aggregate": aggregate(reports, protocol["seeds"]),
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
        "selected_candidate": selected,
        "sealed_test_cases": len(test_ids),
        "checkpoint_count": len(reports),
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    d, provenance = data()
    if provenance["snapshot_sha256"] != protocol["data_snapshot_sha256"]:
        raise ValueError("Historical data snapshot changed")
    source = ROOT / protocol["source"]
    reports = []
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for seed in protocol["seeds"]:
            checkpoint = source / f"s{seed}" / "model.pt"
            replay = {
                "seed": seed,
                "checkpoint_sha256": sha(checkpoint),
                **cohorts(infer(HierarchicalStateOperator.load(checkpoint), d), d),
            }
            saved = json.loads((output / f"s{seed}.json").read_text(encoding="utf-8"))
            if replay != saved:
                raise ValueError(f"Replay mismatch for seed {seed}")
            reports.append(replay)
    if reports != summary["reports"]:
        raise ValueError("Saved report replay mismatch")
    if aggregate(reports, protocol["seeds"]) != summary["aggregate"]:
        raise ValueError("Aggregate replay mismatch")
    return {
        "status": "verified_hro_temporal_channel_postselection_audit",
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

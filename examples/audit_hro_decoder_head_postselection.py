"""Audit selected HRO decoder heads on the sealed historical test cohort.

The internal 6/2 split fixes the architecture choice before this audit. The
four sealed test cases are opened only for post-selection reporting and never
change the selected candidate.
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


DEFAULT_INPUT = ROOT / "evidence/experiments/hro_decoder_head_confirmation_20261124"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_decoder_head_postselection_20261124"


def run(source: Path = DEFAULT_INPUT, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new decoder-head post-selection audit directory")
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    selected_candidate = summary["gates"]["selected_candidate"]
    if not selected_candidate or selected_candidate == "protected_state_control":
        raise ValueError("The internal selection did not produce a candidate")
    d, provenance = data()
    expected_test = sorted(d["case_ids"][d["split"] == "test"].tolist())
    expected_protocol_test = sorted(
        [
            "confirm_temporal12_02_confirm50_reca_024_r35_t175_p0756_v0981_t2p4_1c_2c",
            "confirm_temporal12_06_confirm50_reca_011_r38_t190_p0972_v1230_t2p4_1c_3c",
            "confirm_temporal12_10_confirm50_recas_047_r40_t200_p1584_v1019_t2p4_1c_2c",
            "confirm_temporal12_12_confirm50_recas_031_r38_t190_p1752_v1230_t2p4_1c_3c",
        ]
    )
    if expected_test != expected_protocol_test:
        raise ValueError("Sealed test cohort changed")
    output.mkdir(parents=True)
    audit_protocol = {
        "status": "written_before_postselection_inference",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source / "summary.json"),
        "data_snapshot_sha256": provenance["snapshot_sha256"],
        "sealed_test_case_ids": expected_test,
        "candidates": list(protocol["candidates"]),
        "seeds": list(protocol["seeds"]),
        "selection_boundary": "Architecture selected from internal 6/2 gates before opening the four test cases",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", audit_protocol)

    rows: dict[str, list[dict[str, object]]] = {
        candidate: [] for candidate in protocol["candidates"]
    }
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            for seed in protocol["seeds"]:
                checkpoint = source / candidate / f"s{seed}" / "model.pt"
                model = HierarchicalStateOperator.load(checkpoint)
                arrays = infer(model, d)
                report = {
                    "candidate": candidate,
                    "seed": seed,
                    "checkpoint_sha256": sha(checkpoint),
                    **cohorts(arrays, d),
                }
                (output / candidate).mkdir(parents=True, exist_ok=True)
                write(output / candidate / f"s{seed}.json", report)
                rows[candidate].append(report)

    aggregated = {
        candidate: aggregate(candidate_rows, protocol["seeds"])
        for candidate, candidate_rows in rows.items()
    }
    result = {
        "status": "completed_hro_decoder_head_postselection_audit",
        "selection_boundary": audit_protocol["selection_boundary"],
        "sealed_test_case_ids": expected_test,
        "aggregated": aggregated,
        "selected_candidate": selected_candidate,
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
        "candidate_count": len(rows),
        "checkpoint_count": sum(len(values) for values in rows.values()),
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
    source = ROOT / protocol["source"]
    if provenance["snapshot_sha256"] != protocol["data_snapshot_sha256"]:
        raise ValueError("Data snapshot changed")
    expected_test = sorted(d["case_ids"][d["split"] == "test"].tolist())
    if expected_test != protocol["sealed_test_case_ids"]:
        raise ValueError("Sealed test cohort changed")
    rows: dict[str, list[dict[str, object]]] = {
        candidate: [] for candidate in protocol["candidates"]
    }
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            for seed in protocol["seeds"]:
                checkpoint = source / candidate / f"s{seed}" / "model.pt"
                model = HierarchicalStateOperator.load(checkpoint)
                arrays = infer(model, d)
                saved = json.loads(
                    (output / candidate / f"s{seed}.json").read_text(encoding="utf-8")
                )
                replay = {
                    "candidate": candidate,
                    "seed": seed,
                    "checkpoint_sha256": sha(checkpoint),
                    **cohorts(arrays, d),
                }
                if replay != saved:
                    raise ValueError(f"Replay mismatch: {candidate}/s{seed}")
                rows[candidate].append(replay)
    aggregated = {
        candidate: aggregate(candidate_rows, protocol["seeds"])
        for candidate, candidate_rows in rows.items()
    }
    if aggregated != summary["aggregated"]:
        raise ValueError("Aggregate replay mismatch")
    return {
        "status": "verified_hro_decoder_head_postselection_audit",
        "checkpoint_replays": sum(len(values) for values in rows.values()),
        "sealed_test_cases": len(protocol["sealed_test_case_ids"]),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

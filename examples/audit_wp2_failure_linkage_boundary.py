"""Audit the current WP2 failure-label linkage boundary.

This is a read-only source-level audit.  It reconciles the archived static
failure-event corpus, the current 63-case scalar snapshot and the historical
12-case HRO state-field snapshot.  It keeps physical-invalid, execution-domain
and non-exportable negatives as distinct classes and never infers a missing
label from another corpus.  No model is fitted and no physical solver is run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .multicycle_multistep import ROOT, write


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_failure_linkage_boundary_20261203_r1"
DEFAULT_SCALAR = ROOT / "data/scalar63.npz"
DEFAULT_HRO = ROOT / "data/historical12_state.npz"
DEFAULT_HRO_JSON = ROOT / "data/historical12_state.json"
DEFAULT_RECONCILIATION = ROOT / "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json"
DEFAULT_HRO_BINDING = ROOT / "evidence/local_studies/wp2_hro_binding_20261126_r1/audit.json"
DEFAULT_HRO_BINDING_PROTOCOL = ROOT / "evidence/local_studies/wp2_hro_binding_20261126_r1/protocol.json"
DEFAULT_CURRENT_CONTRACT = ROOT / "evidence/local_studies/wp2_failure_label_contract_20261124_r4/audit.json"
DEFAULT_STATIC_FAILURE = ROOT / "evidence/local_studies/wp2_failure_label_linkage_curated_20261124/audit.json"
DEFAULT_STATIC_EVENTS = ROOT.parent.parent / "gx101r1/SciML/datasets/v1.0/failure_events.csv"
DEFAULT_STATIC_SCALARS = ROOT.parent.parent / "gx101r1/SciML/datasets/v1.0/scalar_cases.csv"

PUBLIC_LABELS = {"reca": "Parameter 1", "recas": "Parameter 2"}
GROUP_RE = re.compile(r"_(reca|recas)_", re.IGNORECASE)
SIGNATURE_RE = re.compile(
    r"_(reca|recas)_\d+_(r\d+_t\d+_p\d+_v\d+_t2p\d+_\d+c)",
    re.IGNORECASE,
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def public_group(case_id: str) -> str | None:
    match = GROUP_RE.search(case_id)
    return PUBLIC_LABELS.get(match.group(1).lower()) if match else None


def signature(case_id: str) -> tuple[str, str] | None:
    match = SIGNATURE_RE.search(case_id)
    if match is None:
        return None
    return PUBLIC_LABELS[match.group(1).lower()], match.group(2).lower()


def _current_snapshot(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as loaded:
        case_ids = loaded["case_ids"].astype(str).tolist()
        split = loaded["split"].astype(str).tolist()
        if len(case_ids) != 63 or len(split) != 63:
            raise ValueError("current scalar snapshot is not the expected 63-case shape")
    groups = Counter(public_group(case_id) for case_id in case_ids)
    if None in groups:
        raise ValueError("current scalar snapshot contains an unrecognized parameter group")
    return {
        "case_count": len(case_ids),
        "parameter_group_counts": dict(sorted(groups.items())),
        "split_counts": {
            group: dict(sorted(Counter(split[i] for i, case_id in enumerate(case_ids) if public_group(case_id) == group).items()))
            for group in sorted(groups)
        },
        "case_ids_sha256": hashlib.sha256("\n".join(case_ids).encode("utf-8")).hexdigest(),
    }


def _hro_snapshot(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as loaded:
        case_ids = loaded["case_ids"].astype(str).tolist()
        cycles = loaded["cycles"].astype(int).tolist()
        split = loaded["split"].astype(str).tolist()
        if len(case_ids) != 12 or len(cycles) != 12 or len(split) != 12:
            raise ValueError("HRO snapshot is not the expected 12-case shape")
    groups = Counter(public_group(case_id) for case_id in case_ids)
    if None in groups:
        raise ValueError("HRO snapshot contains an unrecognized parameter group")
    cycle_counts = Counter("three_cycle" if cycle == 3 else "two_cycle" if cycle == 2 else f"{cycle}_cycle" for cycle in cycles)
    group_cycle_counts = Counter(
        f"{public_group(case_id)} / {'three_cycle' if cycle == 3 else 'two_cycle' if cycle == 2 else f'{cycle}_cycle'}"
        for case_id, cycle in zip(case_ids, cycles)
    )
    return {
        "case_count": len(case_ids),
        "parameter_group_counts": dict(sorted(groups.items())),
        "split_counts": dict(sorted(Counter(split).items())),
        "cycle_counts": dict(sorted(cycle_counts.items())),
        "parameter_group_cycle_counts": dict(sorted(group_cycle_counts.items())),
        "case_ids_sha256": hashlib.sha256("\n".join(case_ids).encode("utf-8")).hexdigest(),
    }


def _reconciled_labels(path: Path) -> dict[str, Any]:
    record = read_json(path)
    if record.get("status") != "verified_scalar63_failure_labels_reconciled":
        raise ValueError("unexpected scalar failure reconciliation status")
    labels = record.get("all_case_labels", [])
    if len(labels) != 63 or record.get("valid_physics_case_count") != 54 or record.get("invalid_case_count") != 9:
        raise ValueError("scalar reconciliation counts changed")
    by_group: dict[str, Counter[str]] = defaultdict(Counter)
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for row in labels:
        group = PUBLIC_LABELS.get(str(row.get("material_id", "")).lower())
        if group is None:
            raise ValueError("scalar reconciliation contains an unrecognized material group")
        label = str(row["failure_label"])
        by_group[group][label] += 1
        by_split[str(row["split"])][label] += 1
    invalid_labels = {
        str(label): int(count)
        for label, count in record["invalid_case_counts_by_label"].items()
    }
    return {
        "status": record["status"],
        "case_count": int(record["scalar_case_count"]),
        "valid_physics_case_count": int(record["valid_physics_case_count"]),
        "invalid_case_count": int(record["invalid_case_count"]),
        "invalid_case_counts_by_label": invalid_labels,
        "invalid_case_counts_by_split": {str(k): int(v) for k, v in record["invalid_case_counts_by_split"].items()},
        "label_counts_by_parameter_group": {
            group: dict(sorted(counter.items())) for group, counter in sorted(by_group.items())
        },
        "label_counts_by_split": {
            split: dict(sorted(counter.items())) for split, counter in sorted(by_split.items())
        },
        "invalid_case_ids": [
            {
                "parameter_group": public_group(str(row["case_id"])),
                "split": str(row["split"]),
                "failure_class": str(row["failure_label"]),
            }
            for row in record["invalid_cases"]
        ],
        "target_policy": record["target_policy"],
    }


def _static_corpus(path: Path) -> dict[str, Any]:
    record = read_json(path)
    expected = {
        "event_rows": 270,
        "physical_design_event_rows": 256,
        "solver_validation_event_rows": 14,
        "matched_event_rows": 256,
        "unmatched_design_event_rows": 0,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"static failure corpus count changed: {key}")
    return {
        "event_rows": int(record["event_rows"]),
        "physical_design_event_rows": int(record["physical_design_event_rows"]),
        "solver_validation_event_rows": int(record["solver_validation_event_rows"]),
        "matched_physical_design_rows": int(record["matched_event_rows"]),
        "unmatched_physical_design_rows": int(record["unmatched_design_event_rows"]),
        "failure_stage_counts": record["failure_stage_counts"],
        "failure_class_counts": record["failure_class_counts"],
        "physical_design_join_verified": bool(record["archived_v1_design_failure_labels_linked"]),
        "solver_validation_is_separate_scope": int(record["solver_validation_events_outside_scalar_cases"]) == 14,
    }


def _build_summary(
    scalar_path: Path,
    hro_path: Path,
    hro_json_path: Path,
    reconciliation_path: Path,
    hro_binding_path: Path,
    hro_binding_protocol_path: Path,
    current_contract_path: Path,
    static_failure_path: Path,
) -> dict[str, Any]:
    current = _current_snapshot(scalar_path)
    hro = _hro_snapshot(hro_path)
    reconciliation = _reconciled_labels(reconciliation_path)
    hro_binding = read_json(hro_binding_path)
    hro_binding_protocol = read_json(hro_binding_protocol_path)
    current_contract = read_json(current_contract_path)
    static = _static_corpus(static_failure_path)

    scalar_ids = set(np.load(scalar_path, allow_pickle=False)["case_ids"].astype(str).tolist())
    hro_ids = set(np.load(hro_path, allow_pickle=False)["case_ids"].astype(str).tolist())
    exact_intersection = sorted(scalar_ids & hro_ids)
    scalar_signatures = {signature(case_id) for case_id in scalar_ids}
    hro_signatures = {signature(case_id) for case_id in hro_ids}
    scalar_signatures.discard(None)
    hro_signatures.discard(None)
    signature_intersection = sorted(scalar_signatures & hro_signatures)

    if exact_intersection or signature_intersection:
        raise ValueError("unexpected scalar/HRO overlap")
    if current_contract.get("binding", {}).get("bound_count") != 0:
        raise ValueError("current scalar contract unexpectedly has bound failure labels")
    if current_contract.get("archived_failure_event_overlap_count") != 0:
        raise ValueError("current scalar snapshot unexpectedly overlaps static events")
    if hro_binding.get("state_field_failure_binding_established") is not False:
        raise ValueError("HRO binding audit unexpectedly authorizes failure linkage")
    if hro_binding.get("scalar_failure_prediction_authorized_for_hro") is not False:
        raise ValueError("HRO binding audit unexpectedly authorizes scalar risk prediction")
    if hro_binding_protocol.get("fresh_solver_calls") != 0:
        raise ValueError("HRO binding protocol reports a solver call")

    return {
        "status": "verified_wp2_failure_linkage_boundary",
        "schema": "wp2_failure_linkage_boundary_v1",
        "audit_date": "2026-12-03",
        "static_failure_corpus": static,
        "current_scalar_snapshot": {
            **current,
            "failure_labels_bound": False,
            "failure_label_contract_bound_count": int(current_contract["binding"]["bound_count"]),
            "static_event_case_overlap_count": int(current_contract["archived_failure_event_overlap_count"]),
            "reconciliation": reconciliation,
        },
        "hro_state_field_snapshot": {
            **hro,
            "failure_labels_bound": False,
            "scalar_case_exact_intersection_count": len(exact_intersection),
            "scalar_case_signature_intersection_count": len(signature_intersection),
        },
        "linkage_boundary": {
            "scalar_to_hro_exact_case_overlap": len(exact_intersection),
            "scalar_to_hro_canonical_signature_overlap": len(signature_intersection),
            "state_field_failure_binding_established": False,
            "scalar_failure_prediction_authorized_for_hro": False,
            "missing_labels_are_not_pass_labels": True,
            "failure_classes_must_remain_separate": [
                "physics_invalid_case_index",
                "execution_domain_failure",
                "completed_nonexportable_negative",
                "solver_validation_event",
            ],
            "interpretation": (
                "The archived static failure corpus is internally joined and auditable, but it is a separate "
                "cohort from both the current 63-case scalar snapshot and the 12-case HRO state-field snapshot. "
                "The current scalar snapshot has no bound failure-label column. No failure label is transferred, "
                "imputed, or used to authorize an HRO failure predictor."
            ),
        },
        "source_semantics": {
            "current_scalar_contract_status": current_contract["status"],
            "hro_binding_status": hro_binding["status"],
            "reconciliation_status": reconciliation["status"],
            "static_failure_status": "verified_archived_failure_label_partition",
            "hro_binding_protocol_sha256": sha(hro_binding_protocol_path),
            "source_json_read_for_provenance": [relative(hro_json_path)],
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "calibration_or_test_data_used_for_model_selection": False,
    }


def _input_records(paths: dict[str, Path]) -> dict[str, dict[str, str]]:
    return {
        name: {"path": str(path.resolve()).replace("\\", "/"), "sha256": sha(path)}
        for name, path in paths.items()
    }


def run(
    scalar_path: Path = DEFAULT_SCALAR,
    hro_path: Path = DEFAULT_HRO,
    hro_json_path: Path = DEFAULT_HRO_JSON,
    reconciliation_path: Path = DEFAULT_RECONCILIATION,
    hro_binding_path: Path = DEFAULT_HRO_BINDING,
    hro_binding_protocol_path: Path = DEFAULT_HRO_BINDING_PROTOCOL,
    current_contract_path: Path = DEFAULT_CURRENT_CONTRACT,
    static_failure_path: Path = DEFAULT_STATIC_FAILURE,
    static_events_path: Path = DEFAULT_STATIC_EVENTS,
    static_scalars_path: Path = DEFAULT_STATIC_SCALARS,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise FileExistsError("use a new WP2 failure-linkage boundary directory")
    paths = {
        "scalar63.npz": scalar_path.resolve(),
        "historical12_state.npz": hro_path.resolve(),
        "historical12_state.json": hro_json_path.resolve(),
        "scalar_failure_reconciliation.json": reconciliation_path.resolve(),
        "hro_binding_audit.json": hro_binding_path.resolve(),
        "hro_binding_protocol.json": hro_binding_protocol_path.resolve(),
        "current_failure_contract.json": current_contract_path.resolve(),
        "static_failure_audit.json": static_failure_path.resolve(),
        "static_failure_events.csv": static_events_path.resolve(),
        "static_scalar_cases.csv": static_scalars_path.resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_wp2_failure_linkage_boundary_audit",
        "schema": "wp2_failure_linkage_boundary_v1",
        "inputs": _input_records(paths),
        "public_parameter_labels": ["Parameter 1", "Parameter 2"],
        "failure_class_policy": {
            "physics_invalid_case_index": "physical validity negative",
            "execution_domain_failure": "solver/execution-domain failure",
            "completed_nonexportable_negative": "completed run without an exportable observation contract",
            "solver_validation_event": "separate validation scope, not a physical-design label",
        },
        "fitting": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "calibration_or_test_data_used_for_model_selection": False,
    }
    write(output / "protocol.json", protocol)
    summary = _build_summary(
        scalar_path.resolve(),
        hro_path.resolve(),
        hro_json_path.resolve(),
        reconciliation_path.resolve(),
        hro_binding_path.resolve(),
        hro_binding_protocol_path.resolve(),
        current_contract_path.resolve(),
        static_failure_path.resolve(),
    )
    write(output / "summary.json", summary)
    verification = {
        "status": "verified_wp2_failure_linkage_boundary",
        "protocol_sha256": sha(output / "protocol.json"),
        "summary_sha256": sha(output / "summary.json"),
        "checks": {
            "static_physical_design_join_verified": summary["static_failure_corpus"]["physical_design_join_verified"],
            "static_solver_validation_separate": summary["static_failure_corpus"]["solver_validation_is_separate_scope"],
            "current_scalar_case_count_63": summary["current_scalar_snapshot"]["case_count"] == 63,
            "current_scalar_failure_labels_unbound": not summary["current_scalar_snapshot"]["failure_labels_bound"],
            "current_static_event_overlap_zero": summary["current_scalar_snapshot"]["static_event_case_overlap_count"] == 0,
            "hro_case_count_12": summary["hro_state_field_snapshot"]["case_count"] == 12,
            "scalar_hro_exact_overlap_zero": summary["linkage_boundary"]["scalar_to_hro_exact_case_overlap"] == 0,
            "scalar_hro_signature_overlap_zero": summary["linkage_boundary"]["scalar_to_hro_canonical_signature_overlap"] == 0,
            "hro_failure_prediction_unauthorized": not summary["linkage_boundary"]["scalar_failure_prediction_authorized_for_hro"],
            "failure_class_separation_recorded": len(summary["linkage_boundary"]["failure_classes_must_remain_separate"]) == 4,
            "fresh_training_calls_zero": summary["fresh_training_calls"] == 0,
            "fresh_solver_calls_zero": summary["fresh_solver_calls"] == 0,
        },
    }
    if not all(verification["checks"].values()):
        raise ValueError("WP2 failure-linkage boundary verification failed")
    write(output / "verification.json", verification)
    return {
        "status": verification["status"],
        "current_scalar_case_count": summary["current_scalar_snapshot"]["case_count"],
        "current_invalid_case_count": summary["current_scalar_snapshot"]["reconciliation"]["invalid_case_count"],
        "hro_case_count": summary["hro_state_field_snapshot"]["case_count"],
        "scalar_hro_exact_overlap": 0,
        "scalar_hro_signature_overlap": 0,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = output.resolve()
    protocol = read_json(output / "protocol.json")
    summary = read_json(output / "summary.json")
    verification = read_json(output / "verification.json")
    paths = {name: Path(record["path"]) for name, record in protocol["inputs"].items()}
    for name, record in protocol["inputs"].items():
        if sha(paths[name]) != record["sha256"]:
            raise ValueError(f"input hash changed: {name}")
    rebuilt = _build_summary(
        paths["scalar63.npz"],
        paths["historical12_state.npz"],
        paths["historical12_state.json"],
        paths["scalar_failure_reconciliation.json"],
        paths["hro_binding_audit.json"],
        paths["hro_binding_protocol.json"],
        paths["current_failure_contract.json"],
        paths["static_failure_audit.json"],
    )
    if summary != rebuilt:
        raise ValueError("WP2 failure-linkage summary does not replay")
    if verification["protocol_sha256"] != sha(output / "protocol.json"):
        raise ValueError("protocol hash mismatch")
    if verification["summary_sha256"] != sha(output / "summary.json"):
        raise ValueError("summary hash mismatch")
    if not all(verification["checks"].values()):
        raise ValueError("verification record contains a failed check")
    return {
        "status": verification["status"],
        "current_scalar_case_count": summary["current_scalar_snapshot"]["case_count"],
        "current_invalid_case_count": summary["current_scalar_snapshot"]["reconciliation"]["invalid_case_count"],
        "hro_case_count": summary["hro_state_field_snapshot"]["case_count"],
        "scalar_hro_exact_overlap": 0,
        "scalar_hro_signature_overlap": 0,
        "fresh_training_calls": 0,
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

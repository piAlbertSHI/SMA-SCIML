"""Audit categorical material coverage and the Parameter 3 boundary.

The audit reads existing CSV/JSON/NPZ records only.  It separates categorical
material groups from continuous geometry and operating variation and does not
fit a model, open a sealed test field or launch a physical solver.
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


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/material_generalization_boundary_20261203_r1"
DEFAULT_DATASET = ROOT.parent.parent / "gx101r1/SciML/datasets/v12-learning-existing63-20260910"
DEFAULT_SCALAR = ROOT / "data/scalar63.npz"
DEFAULT_HISTORICAL_AUDIT = ROOT / "evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1/audit.json"

PUBLIC_LABELS = {"recA": "Parameter 1", "recAs": "Parameter 2"}
CASE_RE = re.compile(r"paper220_(reca|recas)_\d+_r(\d+)_t(\d+)_")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def _current_inventory(dataset_root: Path, scalar_path: Path) -> dict[str, Any]:
    rows = list(csv.DictReader((dataset_root / "case_index.csv").open(encoding="utf-8-sig", newline="")))
    if len(rows) != 63:
        raise ValueError(f"expected 63 current rows, got {len(rows)}")
    material_counts = Counter(row["material_id"] for row in rows)
    combo_counts: Counter[tuple[str, float, float]] = Counter(
        (row["material_id"], float(row["radius_m"]), float(row["thickness_m"])) for row in rows
    )
    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    scalar = np.load(scalar_path, allow_pickle=False)
    if scalar["case_ids"].shape != (63,) or scalar["split"].shape != (63,):
        raise ValueError("scalar63 snapshot shape changed")
    if set(scalar["case_ids"].tolist()) != {row["case_id"] for row in rows}:
        raise ValueError("scalar63 case IDs do not match current index")
    for case_id, split, row in zip(scalar["case_ids"].tolist(), scalar["split"].tolist(), rows):
        if case_id != row["case_id"]:
            raise ValueError("scalar63 and case_index ordering changed")
        split_counts[PUBLIC_LABELS[row["material_id"]]][str(split)] += 1

    public_material_counts = {PUBLIC_LABELS[key]: int(value) for key, value in material_counts.items()}
    public_combos = [
        {
            "parameter_group": PUBLIC_LABELS[material],
            "radius_m": radius,
            "thickness_m": thickness,
            "case_count": int(count),
        }
        for (material, radius, thickness), count in sorted(combo_counts.items())
    ]
    return {
        "case_count": len(rows),
        "parameter_group_counts": public_material_counts,
        "parameter_group_split_counts": {
            group: dict(sorted(counts.items())) for group, counts in sorted(split_counts.items())
        },
        "unique_radius_m": sorted({float(row["radius_m"]) for row in rows}),
        "unique_thickness_m": sorted({float(row["thickness_m"]) for row in rows}),
        "unique_exchange_duration_s": sorted({float(row["exchange_duration_s"]) for row in rows}),
        "parameter_geometry_combinations": public_combos,
        "parameter2_geometry_combination_count": sum(
            1 for row in public_combos if row["parameter_group"] == "Parameter 2"
        ),
        "test_parameter_groups": sorted(
            group for group, counts in split_counts.items() if counts.get("test", 0) > 0
        ),
    }


def _historical_inventory(audit: dict[str, Any]) -> dict[str, Any]:
    if audit.get("status") != "passed_archived_multicycle_state_field_contract_audit":
        raise ValueError("unexpected historical expansion audit status")
    source_cases = audit.get("source_case_hashes", {})
    if len(source_cases) != 12:
        raise ValueError("expected 12 historical source cases")
    group_counts: Counter[str] = Counter()
    cycle_counts: Counter[str] = Counter()
    combinations: Counter[tuple[str, float, float]] = Counter()
    parse_failures: list[str] = []
    for case_id in source_cases:
        match = CASE_RE.search(case_id)
        if not match:
            parse_failures.append(case_id)
            continue
        raw_group, radius_mm, thickness_um = match.groups()
        group = PUBLIC_LABELS["recA" if raw_group == "reca" else "recAs"]
        radius = int(radius_mm) / 1000.0
        thickness = int(thickness_um) / 1_000_000.0
        group_counts[group] += 1
        cycle_counts[group + (" / three-cycle" if "_3c" in case_id else " / two-cycle")] += 1
        combinations[(group, radius, thickness)] += 1
    if parse_failures:
        raise ValueError(f"could not parse historical case IDs: {parse_failures}")
    expected_counts = {str(key): int(value) for key, value in group_counts.items()}
    return {
        "case_count": int(audit["case_count"]),
        "cycle_counts": audit["cycle_counts"],
        "parameter_group_counts": expected_counts,
        "parameter_group_cycle_counts": {key: int(value) for key, value in sorted(cycle_counts.items())},
        "parameter_geometry_combinations": [
            {
                "parameter_group": group,
                "radius_m": radius,
                "thickness_m": thickness,
                "case_count": int(count),
            }
            for (group, radius, thickness), count in sorted(combinations.items())
        ],
        "exact_condition_overlap_with_current_hro": int(audit["exact_condition_overlap_with_current_hro"]),
        "physical_fingerprint_match": audit["current_hro_physics_sha256"]
        if "current_hro_physics_sha256" in audit
        else audit["current_hro_physics_fingerprint"],
        "source_mat_artifacts_available": int(audit["source_mat_artifacts_available"]),
        "fresh_training_calls": int(audit["fresh_training_calls"]),
        "fresh_solver_calls": int(audit["fresh_solver_calls"]),
    }


def _summary(dataset_root: Path, scalar_path: Path, historical_audit_path: Path) -> dict[str, Any]:
    historical_audit = _json(historical_audit_path)
    current = _current_inventory(dataset_root, scalar_path)
    historical = _historical_inventory(historical_audit)
    current_groups = set(current["parameter_group_counts"])
    historical_groups = set(historical["parameter_group_counts"])
    all_groups = sorted(current_groups | historical_groups)
    if all_groups != ["Parameter 1", "Parameter 2"]:
        raise ValueError(f"unexpected parameter groups: {all_groups}")
    return {
        "status": "verified_material_generalization_data_boundary",
        "schema": "material_generalization_boundary_v1",
        "current_single_cycle": current,
        "historical_multicycle": historical,
        "observed_parameter_groups": all_groups,
        "parameter3_supported": False,
        "parameter3_boundary": {
            "categorical_groups_observed": all_groups,
            "required_before_parameter3": [
                "additional compatible cases with a third categorical constitutive group",
                "declared constitutive parameter metadata and source provenance",
                "group-held-out frozen evaluation split",
                "independent physical truth not used for tuning",
            ],
            "continuous_variation_is_not_parameter3": True,
        },
        "generalization_claim_status": {
            "within_group_interpolation": "descriptive_only",
            "cross_group_transfer": "not_established",
            "unseen_parameter_group_transfer": "not_available",
            "geometry_transfer": "limited_by_fixed_R_over_t_and_group_coverage",
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": (
            "Both current and historical compatible cohorts contain exactly two categorical parameter groups. "
            "The observed continuous geometry and operating variation does not create a third group, and no "
            "Parameter 3 claim is supported by existing data."
        ),
    }


def run(
    dataset_root: Path = DEFAULT_DATASET,
    scalar_path: Path = DEFAULT_SCALAR,
    historical_audit_path: Path = DEFAULT_HISTORICAL_AUDIT,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    scalar_path = scalar_path.resolve()
    historical_audit_path = historical_audit_path.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError("use a new material-boundary audit directory")
    input_paths = {
        "case_index.csv": dataset_root / "case_index.csv",
        "quality_report.json": dataset_root / "quality_report.json",
        "provenance.json": dataset_root / "provenance.json",
        "scalar63.npz": scalar_path,
        "historical_expansion_audit.json": historical_audit_path,
    }
    for path in input_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_material_generalization_boundary_audit",
        "schema": "material_generalization_boundary_v1",
        "inputs": {
            name: {"path": _path(path), "sha256": sha(path)}
            for name, path in input_paths.items()
        },
        "public_parameter_labels": ["Parameter 1", "Parameter 2"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_data_access": False,
    }
    write(output / "protocol.json", protocol)
    summary = _summary(dataset_root, scalar_path, historical_audit_path)
    write(output / "summary.json", summary)
    verification = {
        "status": "verified_material_generalization_data_boundary",
        "protocol_sha256": sha(output / "protocol.json"),
        "summary_sha256": sha(output / "summary.json"),
        "checks": {
            "current_case_count_63": summary["current_single_cycle"]["case_count"] == 63,
            "current_parameter_groups_exactly_two": summary["observed_parameter_groups"] == ["Parameter 1", "Parameter 2"],
            "historical_case_count_12": summary["historical_multicycle"]["case_count"] == 12,
            "historical_two_and_three_cycle_counts": summary["historical_multicycle"]["cycle_counts"] == {"two_cycle": 10, "three_cycle": 2},
            "current_test_group_is_parameter1_only": summary["current_single_cycle"]["test_parameter_groups"] == ["Parameter 1"],
            "parameter3_not_supported": summary["parameter3_supported"] is False,
            "fresh_training_calls_zero": summary["fresh_training_calls"] == 0,
            "fresh_solver_calls_zero": summary["fresh_solver_calls"] == 0,
        },
    }
    if not all(verification["checks"].values()):
        raise ValueError("material generalization verification failed")
    write(output / "verification.json", verification)
    return {
        "status": verification["status"],
        "current_case_count": summary["current_single_cycle"]["case_count"],
        "historical_case_count": summary["historical_multicycle"]["case_count"],
        "observed_parameter_groups": summary["observed_parameter_groups"],
        "parameter3_supported": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = output.resolve()
    protocol = _json(output / "protocol.json")
    summary = _json(output / "summary.json")
    verification = _json(output / "verification.json")
    input_paths = {name: Path(record["path"]) for name, record in protocol["inputs"].items()}
    for name, record in protocol["inputs"].items():
        if sha(input_paths[name]) != record["sha256"]:
            raise ValueError(f"input hash changed: {name}")
    rebuilt = _summary(input_paths["case_index.csv"].parent, input_paths["scalar63.npz"], input_paths["historical_expansion_audit.json"])
    if summary != rebuilt:
        raise ValueError("material boundary summary does not replay")
    if verification["protocol_sha256"] != sha(output / "protocol.json"):
        raise ValueError("protocol hash mismatch")
    if verification["summary_sha256"] != sha(output / "summary.json"):
        raise ValueError("summary hash mismatch")
    if not all(verification["checks"].values()):
        raise ValueError("verification record contains a failed check")
    return {
        "status": verification["status"],
        "current_case_count": summary["current_single_cycle"]["case_count"],
        "historical_case_count": summary["historical_multicycle"]["case_count"],
        "observed_parameter_groups": summary["observed_parameter_groups"],
        "parameter3_supported": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--scalar", type=Path, default=DEFAULT_SCALAR)
    parser.add_argument("--historical-audit", type=Path, default=DEFAULT_HISTORICAL_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(
        args.dataset_root, args.scalar, args.historical_audit, args.output
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

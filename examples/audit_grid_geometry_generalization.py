"""Reconcile archived grid and geometry transfer diagnostics.

This audit is inference-free: it reads existing summaries, verifies their
manifests and source hashes, and derives a compact frozen-case boundary.  It
does not fit a model, call a physical solver, or claim independent mesh truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/grid_geometry_generalization_20261203_r1"

FNO_SUMMARY = ROOT / "evidence/local_studies/fno2d_resolution_transfer_20261127_r2/summary.json"
FNO_MANIFEST = ROOT / "evidence/local_studies/fno2d_resolution_transfer_20261127_r2/manifest.json"
HRO_PROTOCOL = ROOT / "evidence/local_studies/hro_coordinate_grid_transfer_20261126/protocol.json"
HRO_SUMMARY = ROOT / "evidence/local_studies/hro_coordinate_grid_transfer_20261126/summary.json"
GRAPH_AUDIT = ROOT / "evidence/local_studies/graph_operator_nonuniform_grid_20261124/audit.json"
COVERAGE = ROOT / "evidence/local_studies/dataset_coverage_20261124/coverage.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def close(actual: Any, expected: Any, label: str, atol: float = 1e-12) -> None:
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if not np.isclose(float(actual), float(expected), rtol=0.0, atol=atol):
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
        return
    if actual != expected:
        raise ValueError(f"{label}: {actual!r} != {expected!r}")


def _verify_fno() -> dict[str, Any]:
    summary = load(FNO_SUMMARY)
    manifest = load(FNO_MANIFEST)
    if manifest.get("sha256", {}).get("summary.json") != sha256(FNO_SUMMARY):
        raise ValueError("FNO2D resolution summary manifest mismatch")
    if summary.get("status") != "completed_fno2d_resolution_transfer_diagnostic":
        raise ValueError("Unexpected FNO2D resolution status")
    if summary.get("fresh_training_calls") != 0 or summary.get("fresh_solver_calls") != 0:
        raise ValueError("FNO2D resolution record is not read-only")
    if summary.get("independent_grid_truth") is not False:
        raise ValueError("FNO2D record lost its independent-grid boundary")
    for grid, metrics in summary["aggregate"].items():
        for name, metric in metrics.items():
            if not np.isfinite(metric["mean"]):
                raise ValueError(f"Non-finite FNO2D metric {grid}/{name}")
    baseline = summary["aggregate"]["101"]
    relative = summary["relative_to_101"]
    close(relative["51"]["field_rmse_K"], summary["aggregate"]["51"]["field_rmse_K"]["mean"] / baseline["field_rmse_K"]["mean"] - 1.0, "FNO relative 51")
    close(relative["201"]["field_rmse_K"], summary["aggregate"]["201"]["field_rmse_K"]["mean"] / baseline["field_rmse_K"]["mean"] - 1.0, "FNO relative 201")
    source_hashes = dict(summary["source_sha256"])
    source_mismatches = []
    for relative_path, expected in source_hashes.items():
        path = ROOT / relative_path
        if not path.is_file():
            source_mismatches.append({"path": relative_path, "reason": "missing"})
        else:
            current = sha256(path)
            if current != expected:
                source_mismatches.append({"path": relative_path, "reason": "hash_mismatch", "expected": expected, "current": current})
    return {
        "status": "verified",
        "model": summary["model"],
        "grid_points": summary["grid_points"],
        "training_field_count": summary["training_field_count"],
        "held_out_field_count": summary["held_out_field_count"],
        "relative_to_101": {
            grid: {key: value for key, value in values.items() if key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")}
            for grid, values in relative.items()
        },
        "entry_max_abs_error_K": {grid: metrics["entry_max_abs_error_K"]["mean"] for grid, metrics in summary["aggregate"].items()},
        "independent_grid_truth": False,
        "historical_test_cohort_reused": summary["historical_test_cohort_reused"],
        "source_mismatches": source_mismatches,
        "interpretation": "The FNO2D response changes by about 0.2% across 51/101/201 query points, but labels and inputs are interpolated from the recorded 101-point grid.",
    }


def _verify_hro() -> dict[str, Any]:
    protocol = load(HRO_PROTOCOL)
    summary = load(HRO_SUMMARY)
    if summary.get("status") != "completed_hro_coordinate_grid_transfer_audit":
        raise ValueError("Unexpected HRO coordinate-grid status")
    if summary.get("fresh_training_calls") != 0 or summary.get("fresh_solver_calls") != 0:
        raise ValueError("HRO coordinate-grid record is not read-only")
    if summary.get("independent_grid_truth") is not False or protocol.get("independent_grid_truth") is not False:
        raise ValueError("HRO coordinate-grid record lost its independent-grid boundary")
    if summary.get("artifacts", {}).get("protocol.json") != sha256(HRO_PROTOCOL):
        raise ValueError("HRO coordinate-grid protocol hash mismatch")
    if len(summary.get("rows", [])) != 120:
        raise ValueError("Unexpected HRO coordinate-grid row count")
    aggregate = summary["aggregate"]
    delta = {}
    for candidate in ("protected_state_control", "fluid_separated_balanced"):
        base = aggregate[f"{candidate}/grid101"]
        delta[candidate] = {}
        for grid in ("uniform51", "nonuniform51"):
            current = aggregate[f"{candidate}/{grid}"]
            delta[candidate][grid] = {
                "future_rmse_relative_to_grid101": current["future_rmse_K"]["mean"] / base["future_rmse_K"]["mean"] - 1.0,
                "entry_rmse_relative_to_grid101": current["entry_rmse_K"]["mean"] / base["entry_rmse_K"]["mean"] - 1.0,
                "c3s4_parameter1_future_rmse_K": current["c3s4_by_material"]["recA"]["future_rmse_K"],
                "c3s4_parameter2_future_rmse_K": current["c3s4_by_material"]["recAS"]["future_rmse_K"],
            }
        for grid in ("grid101", "uniform51", "nonuniform51"):
            row = aggregate[f"{candidate}/{grid}"]
            if row["case_count"] != 20 or not np.isfinite(row["future_rmse_K"]["mean"]):
                raise ValueError(f"Invalid HRO aggregate {candidate}/{grid}")
    source_summary = ROOT / protocol["source"] / "summary.json"
    source_mismatch = None
    if sha256(source_summary) != protocol["source_sha256"]:
        source_mismatch = {"expected": protocol["source_sha256"], "current": sha256(source_summary)}
    return {
        "status": "verified",
        "candidate_count": len(protocol["candidates"]),
        "grid_definitions": list(protocol["grid_definitions"]),
        "row_count": len(summary["rows"]),
        "relative_deltas": delta,
        "source_summary_mismatch": source_mismatch,
        "independent_grid_truth": False,
        "interpretation": "HRO coordinate queries remain finite on uniform and nonuniform grids, but all reference fields are interpolated from the 101-point archive and the historical test cohort is reused.",
    }


def _verify_graph() -> dict[str, Any]:
    audit = load(GRAPH_AUDIT)
    if audit.get("status") != "verified_graph_operator_nonuniform_grid_diagnostic":
        raise ValueError("Unexpected graph grid status")
    if audit.get("fresh_training_calls") != 0 or audit.get("fresh_solver_calls") != 0:
        raise ValueError("Graph grid record is not read-only")
    if audit.get("independent_grid_truth") is not False:
        raise ValueError("Graph grid record lost its independent-grid boundary")
    for key in ("uniform_grid_rmse_K", "nonuniform_grid_rmse_K", "relative_rmse_change"):
        if not np.isfinite(float(audit[key])):
            raise ValueError(f"Non-finite graph grid metric: {key}")
    expected = audit["nonuniform_grid_rmse_K"] / audit["uniform_grid_rmse_K"] - 1.0
    close(audit["relative_rmse_change"], expected, "Graph relative change")
    checkpoint = ROOT / audit["checkpoint"]
    return {
        "status": "verified",
        "test_field_count": audit["test_field_count"],
        "uniform_grid_rmse_K": audit["uniform_grid_rmse_K"],
        "nonuniform_grid_rmse_K": audit["nonuniform_grid_rmse_K"],
        "relative_rmse_change": audit["relative_rmse_change"],
        "entry_exact_on_both_grids": audit["entry_max_abs_error_uniform_K"] == 0.0 and audit["entry_max_abs_error_nonuniform_K"] == 0.0,
        "checkpoint_sha256": sha256(checkpoint),
        "independent_grid_truth": False,
        "interpretation": "The graph operator is numerically robust to a nonuniform query grid, but the truth is interpolated from the same uniform archive.",
    }


def _verify_coverage() -> dict[str, Any]:
    coverage = load(COVERAGE)
    current = coverage["generalization_boundary"]
    expected_false = ("material_holdout_verified", "independent_grid_verified", "independent_thickness_ratio_verified", "longer_than_three_cycle_verified", "experimental_or_FE_cross_validation")
    if any(current[key] for key in expected_false):
        raise ValueError("Coverage record unexpectedly closes a generalization boundary")
    single = coverage["archived_63_case_corpus"]
    multi = coverage["historical_12_case_multicycle_snapshot"]
    if single["case_count"] != 63 or multi["case_count"] != 12:
        raise ValueError("Unexpected coverage cohort size")
    return {
        "single_cycle_case_count": single["case_count"],
        "single_cycle_parameter_counts": {"Parameter 1": single["material_counts"]["recA"], "Parameter 2": single["material_counts"]["recAs"]},
        "single_cycle_geometry_pairs": len(single["geometry_pair_counts"]),
        "historical_multicycle_case_count": multi["case_count"],
        "independent_grid_verified": False,
        "independent_thickness_ratio_verified": False,
        "material_holdout_verified": False,
        "interpretation": "The archive contains within-support geometry and coordinate variation, not independent mesh or thickness-ratio truth.",
    }


def evaluate() -> dict[str, Any]:
    return {
        "status": "verified_grid_geometry_generalization_open_boundary",
        "fno2d_resolution": _verify_fno(),
        "hro_coordinate_grid": _verify_hro(),
        "graph_nonuniform_grid": _verify_graph(),
        "data_coverage": _verify_coverage(),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "independent_grid_truth_verified": False,
        "independent_thickness_ratio_verified": False,
        "engineering_acceptance_allowed": False,
        "open_items": [
            "independent mesh or grid truth",
            "frozen geometry holdout with a pre-registered split",
            "independent thickness-ratio holdout",
            "unseen-material confirmation remains separate from geometry transfer",
        ],
        "interpretation": "Existing results support coordinate-query and resolution robustness diagnostics. They do not establish independent grid, geometry or thickness-ratio generalization.",
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new grid-geometry audit directory")
    sources = [FNO_SUMMARY, FNO_MANIFEST, HRO_PROTOCOL, HRO_SUMMARY, GRAPH_AUDIT, COVERAGE]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    protocol = {
        "status": "written_before_grid_geometry_generalization_audit",
        "scope": "read-only reconciliation of existing resolution, coordinate-query and coverage records",
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in sources},
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "parameter_labels": ["Parameter 1", "Parameter 2"],
    }
    output.mkdir(parents=True)
    write(output / "protocol.json", protocol)
    audit = evaluate()
    write(output / "audit.json", audit)
    verification = {
        "status": audit["status"],
        "protocol_sha256": sha256(output / "protocol.json"),
        "audit_sha256": sha256(output / "audit.json"),
        "source_sha256": protocol["source_sha256"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "independent_grid_truth_verified": False,
    }
    write(output / "verification.json", verification)
    return verification


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = Path(output).resolve()
    protocol = load(output / "protocol.json")
    stored = load(output / "audit.json")
    verification = load(output / "verification.json")
    current_sources = {relative: sha256(ROOT / relative) for relative in protocol["source_sha256"]}
    if current_sources != protocol["source_sha256"]:
        raise ValueError("Grid-geometry source evidence changed")
    expected = evaluate()
    if stored != expected:
        raise ValueError("Grid-geometry audit replay mismatch")
    if verification["protocol_sha256"] != sha256(output / "protocol.json") or verification["audit_sha256"] != sha256(output / "audit.json"):
        raise ValueError("Grid-geometry verification hash mismatch")
    return {
        "status": verification["status"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "independent_grid_truth_verified": False,
        "open_item_count": len(stored["open_items"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

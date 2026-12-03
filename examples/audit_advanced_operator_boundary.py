"""Audit the capability boundary of the saved advanced operator branches.

The audit is read-only.  It binds the existing graph, FNO2D and matched
operator evidence, then runs a tiny deterministic interface smoke check on the
current FNO2D and path-graph implementations.  It does not fit a model, read
calibration/test fields, or call a physical solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from SciML.models.operators.fno2d import FNO2DConfig, SpaceTimeFNO2d  # noqa: E402
from SciML.models.operators.graph_operator import (  # noqa: E402
    GraphOperatorConfig,
    PathGraphSpaceTimeOperator,
)


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/advanced_operator_boundary_20261203_r1"
SOURCE_FILES = {
    "branch_comparison": ROOT / "evidence/local_studies/operator_branch_comparison_20261124/comparison.json",
    "graph_nonuniform": ROOT / "evidence/local_studies/graph_operator_nonuniform_grid_20261124/audit.json",
    "fno2d_resolution": ROOT / "evidence/local_studies/fno2d_resolution_transfer_20261127_r2/summary.json",
    "normalized_parity": ROOT / "evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/summary.json",
    "operator_contract": ROOT / "evidence/local_studies/operator_architecture_contract_20261203_r1/summary.json",
    "operator_contract_verification": ROOT / "evidence/local_studies/operator_architecture_contract_20261203_r1/verification.json",
    "fno2d_source": ROOT / "SciML/models/operators/fno2d.py",
    "graph_source": ROOT / "SciML/models/operators/graph_operator.py",
}


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_manifest() -> dict[str, str]:
    manifest: dict[str, str] = {}
    for name, path in SOURCE_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing source for {name}: {_relative(path)}")
        manifest[_relative(path)] = _sha256_file(path)
    return dict(sorted(manifest.items()))


def _validate_existing_evidence() -> dict[str, Any]:
    comparison = _read_json(SOURCE_FILES["branch_comparison"])
    graph = _read_json(SOURCE_FILES["graph_nonuniform"])
    resolution = _read_json(SOURCE_FILES["fno2d_resolution"])
    parity = _read_json(SOURCE_FILES["normalized_parity"])
    contract = _read_json(SOURCE_FILES["operator_contract"])
    contract_verification = _read_json(SOURCE_FILES["operator_contract_verification"])

    if comparison.get("status") != "verified_existing_data_operator_branch_comparison":
        raise ValueError("existing graph/FNO2D branch comparison is not verified")
    if graph.get("status") != "verified_graph_operator_nonuniform_grid_diagnostic":
        raise ValueError("graph nonuniform diagnostic is not verified")
    if resolution.get("status") != "completed_fno2d_resolution_transfer_diagnostic":
        raise ValueError("FNO2D resolution diagnostic is not the expected saved record")
    if parity.get("status") != "completed_normalized_fno2d_operator_parity":
        raise ValueError("normalized FNO2D parity record is not complete")
    if parity.get("verification", {}).get("status") != "verified_normalized_fno2d_operator_parity":
        raise ValueError("normalized parity verification did not pass")
    if contract.get("status") != "computed_operator_architecture_contract_audit":
        raise ValueError("matched operator contract summary is not current")
    if contract_verification.get("status") != "verified_operator_architecture_contract_audit":
        raise ValueError("matched operator contract verification did not pass")

    if int(comparison.get("fresh_training_calls", -1)) != 0 or int(comparison.get("fresh_solver_calls", -1)) != 0:
        raise ValueError("branch comparison records a fresh computation")
    if int(graph.get("fresh_training_calls", -1)) != 0 or int(graph.get("fresh_solver_calls", -1)) != 0:
        raise ValueError("graph diagnostic records a fresh computation")
    if int(resolution.get("fresh_training_calls", -1)) != 0 or int(resolution.get("fresh_solver_calls", -1)) != 0:
        raise ValueError("FNO2D resolution diagnostic records a fresh computation")
    if int(parity.get("verification", {}).get("fresh_training_calls", -1)) != 0:
        raise ValueError("normalized parity records a fresh training call")
    if int(parity.get("verification", {}).get("fresh_solver_calls", -1)) != 0:
        raise ValueError("normalized parity records a fresh solver call")
    if parity.get("verification", {}).get("official_test_labels_loaded") is not False:
        raise ValueError("normalized parity read official test labels")

    rows = {str(row["model"]): row for row in comparison.get("rows", [])}
    required_rows = {"POD/Ridge rank-16", "SpaceTimeFNO2d", "PathGraphSpaceTimeOperator"}
    if not required_rows.issubset(rows):
        raise ValueError(f"branch comparison lacks required rows: {sorted(required_rows - rows)}")

    return {
        "branch_comparison": comparison,
        "graph_nonuniform": graph,
        "fno2d_resolution": resolution,
        "normalized_parity": parity,
        "operator_contract": contract,
        "operator_contract_verification": contract_verification,
    }


def _smoke_check() -> dict[str, Any]:
    torch.manual_seed(20261203)
    dtype = torch.float64
    batch = 2
    nodes = 11
    times = torch.linspace(0.0, 1.0, 7, dtype=dtype)
    uniform_positions = torch.linspace(0.0, 1.0, nodes, dtype=dtype)
    nonuniform_positions = uniform_positions.pow(1.35)
    initial = torch.randn(batch, 2, nodes, dtype=dtype)
    condition = torch.randn(batch, 9, dtype=dtype)

    fno = SpaceTimeFNO2d(FNO2DConfig(width=8, modes_time=3, modes_space=4, layers=2, condition_dim=9))
    fno_output = fno(initial, condition, times=times, positions=uniform_positions)
    fno_entry_error = float(torch.max(torch.abs(fno_output[:, :, 0, :] - initial)).item())
    fno_nonuniform_rejected = False
    try:
        fno(initial, condition, times=times, positions=nonuniform_positions)
    except ValueError:
        fno_nonuniform_rejected = True

    graph = PathGraphSpaceTimeOperator(GraphOperatorConfig(width=8, layers=2, condition_dim=9))
    graph_uniform = graph(initial, condition, times=times, positions=uniform_positions)
    graph_nonuniform = graph(initial, condition, times=times, positions=nonuniform_positions)
    graph_entry_uniform = float(torch.max(torch.abs(graph_uniform[:, :, 0, :] - initial)).item())
    graph_entry_nonuniform = float(torch.max(torch.abs(graph_nonuniform[:, :, 0, :] - initial)).item())

    for name, value in (
        ("fno_output", fno_output),
        ("graph_uniform", graph_uniform),
        ("graph_nonuniform", graph_nonuniform),
    ):
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
    if tuple(fno_output.shape) != (batch, 2, len(times), nodes):
        raise ValueError("FNO2D smoke output shape is incorrect")
    if tuple(graph_uniform.shape) != (batch, 2, len(times), nodes):
        raise ValueError("graph smoke output shape is incorrect")
    if not fno_nonuniform_rejected:
        raise ValueError("FNO2D did not reject the nonuniform grid")
    if fno_entry_error != 0.0 or graph_entry_uniform != 0.0 or graph_entry_nonuniform != 0.0:
        raise ValueError("one advanced operator failed the exact entry gate")

    return {
        "dtype": "float64",
        "batch": batch,
        "time_nodes": len(times),
        "space_nodes": nodes,
        "fno2d": {
            "output_shape": list(fno_output.shape),
            "parameter_count": int(fno.parameter_report()["trainable"]),
            "entry_max_abs_error_K": fno_entry_error,
            "uniform_grid": True,
            "nonuniform_grid_rejected": fno_nonuniform_rejected,
            "finite": True,
        },
        "path_graph": {
            "uniform_output_shape": list(graph_uniform.shape),
            "nonuniform_output_shape": list(graph_nonuniform.shape),
            "parameter_count": int(graph.parameter_report()["trainable"]),
            "entry_max_abs_error_uniform_K": graph_entry_uniform,
            "entry_max_abs_error_nonuniform_K": graph_entry_nonuniform,
            "uniform_grid": True,
            "nonuniform_grid": True,
            "finite": True,
        },
    }


def _make_protocol() -> dict[str, Any]:
    return {
        "status": "prepared_advanced_operator_boundary_audit",
        "date": "2026-12-03",
        "purpose": "Bind saved advanced operator evidence and verify current interface/grid contracts without fitting.",
        "source_files": _source_manifest(),
        "scope": {
            "saved_evidence_only": True,
            "calibration_and_test_fields_read": False,
            "fresh_training_calls_allowed": 0,
            "physical_solver_calls_allowed": 0,
            "independent_grid_truth_available": False,
        },
        "smoke_configuration": {
            "batch": 2,
            "time_nodes": 7,
            "space_nodes": 11,
            "condition_dim": 9,
            "fno2d_grid_policy": "uniform time and uniform space required",
            "path_graph_grid_policy": "strictly increasing time and space; nonuniform space accepted",
            "entry_contract": "exact local-time-zero preservation",
        },
        "audit_script_sha256": _sha256_file(Path(__file__)),
    }


def _make_summary(existing: dict[str, Any], smoke: dict[str, Any]) -> dict[str, Any]:
    comparison = existing["branch_comparison"]
    rows = comparison["rows"]
    row_by_model = {row["model"]: row for row in rows}
    parity = existing["normalized_parity"]
    resolution = existing["fno2d_resolution"]
    graph = existing["graph_nonuniform"]
    contract = existing["operator_contract"]
    return {
        "status": "computed_advanced_operator_boundary_audit",
        "branch_matrix": [
            {
                "model": "POD/Ridge rank-16",
                "role": "deterministic same-split reference",
                "field_rmse_K": row_by_model["POD/Ridge rank-16"]["field_rmse_K"],
                "entry_contract": "exact",
                "grid_evidence": "recorded uniform grid only",
                "promotion_status": "reference only",
            },
            {
                "model": "SpaceTimeFNO2d",
                "role": "regular-grid spectral research branch",
                "field_rmse_K_observed_entry": row_by_model["SpaceTimeFNO2d"]["field_rmse_K"],
                "normalized_parity_field_rmse_K": parity["same_fold_comparison"]["FNO2D_entry_normalized"][
                    "pooled_oof_mean_sd_across_seeds"
                ]["field_rmse_K"]["mean"],
                "entry_contract": "exact",
                "grid_evidence": {
                    "uniform_grid_required": True,
                    "resolution_relative_change_51_vs_101": resolution["relative_to_101"]["51"]["field_rmse_K"],
                    "resolution_relative_change_201_vs_101": resolution["relative_to_101"]["201"]["field_rmse_K"],
                    "independent_grid_truth": False,
                },
                "promotion_status": "research branch",
            },
            {
                "model": "PathGraphSpaceTimeOperator",
                "role": "path-graph spatial research branch",
                "field_rmse_K_observed_entry": row_by_model["PathGraphSpaceTimeOperator"]["field_rmse_K"],
                "entry_contract": "exact",
                "grid_evidence": {
                    "nonuniform_query_supported": True,
                    "interpolated_relative_change": graph["relative_rmse_change"],
                    "independent_grid_truth": graph["independent_grid_truth"],
                },
                "promotion_status": "research branch",
            },
            {
                "model": "Fourier-feature operator / DeepONet",
                "role": "matched case-grouped coordinate/operator references",
                "entry_contract": "exact in the matched WP4 contract",
                "grid_evidence": "no independent grid truth in this audit",
                "promotion_status": "research references",
            },
        ],
        "interface_contract": {
            "source_operator_shape": contract["checks"]["truth_shape"],
            "source_channel_count": contract["checks"]["channel_count"],
            "source_time_nodes": contract["checks"]["time_node_count"],
            "source_radial_nodes": contract["checks"]["radial_node_count"],
            "source_entry_gate_exact": contract["checks"]["all_entry_gates_exact"],
            "source_parameter_groups": contract["checks"]["parameter_group_values"],
            "source_stages": contract["checks"]["stage_values"],
        },
        "smoke_check": smoke,
        "decision": {
            "new_training_required_for_next_step": True,
            "new_training_started": False,
            "automatic_model_promotion": False,
            "independent_validation_required": True,
            "conclusion": (
                "The graph and FNO2D branches have complementary interfaces: graph supports nonuniform queries, "
                "while FNO2D provides regular-grid spectral mixing. Existing diagnostics use interpolated truth and "
                "cannot establish mesh or topology transfer. Keep both as research branches and reserve the next "
                "substantive experiment for an independent frozen cohort or an explicitly authorized new-data budget."
            ),
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "calibration_and_test_fields_read": False,
    }


def _verification_record(protocol: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    smoke = summary["smoke_check"]
    return {
        "status": "verified_advanced_operator_boundary_audit",
        "protocol_sha256": _sha256_bytes(_json_bytes(protocol)),
        "source_manifest_sha256": _sha256_bytes(_json_bytes(protocol["source_files"])),
        "source_evidence_statuses_passed": True,
        "source_file_count": len(protocol["source_files"]),
        "smoke_check_passed": True,
        "fno2d_uniform_contract_passed": smoke["fno2d"]["uniform_grid"],
        "fno2d_nonuniform_rejection_passed": smoke["fno2d"]["nonuniform_grid_rejected"],
        "graph_nonuniform_contract_passed": smoke["path_graph"]["nonuniform_grid"],
        "fno2d_entry_gate_max_abs_error_K": smoke["fno2d"]["entry_max_abs_error_K"],
        "graph_entry_gate_max_abs_error_uniform_K": smoke["path_graph"]["entry_max_abs_error_uniform_K"],
        "graph_entry_gate_max_abs_error_nonuniform_K": smoke["path_graph"]["entry_max_abs_error_nonuniform_K"],
        "all_smoke_outputs_finite": smoke["fno2d"]["finite"] and smoke["path_graph"]["finite"],
        "independent_grid_truth": False,
        "automatic_model_promotion": False,
        "calibration_and_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def _generate(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing evidence directory: {output}")
    protocol = _make_protocol()
    existing = _validate_existing_evidence()
    smoke = _smoke_check()
    summary = _make_summary(existing, smoke)
    output.mkdir(parents=True, exist_ok=False)
    _write_new(output / "protocol.json", _json_bytes(protocol))
    _write_new(output / "summary.json", _json_bytes(summary))
    return {"status": "generated_pending_verify_only", "output": _relative(output), "fresh_training_calls": 0, "fresh_solver_calls": 0}


def _verify(output: Path) -> dict[str, Any]:
    required = (output / "protocol.json", output / "summary.json")
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(f"generation artifacts are incomplete in {output}")
    saved_protocol = _read_json(output / "protocol.json")
    current_protocol = _make_protocol()
    if saved_protocol != current_protocol:
        raise ValueError("protocol/source hashes differ from the current advanced-operator inputs")
    existing = _validate_existing_evidence()
    smoke = _smoke_check()
    expected_summary = _make_summary(existing, smoke)
    actual_summary = (output / "summary.json").read_bytes()
    if actual_summary != _json_bytes(expected_summary):
        raise ValueError("summary does not exactly recompute from current saved evidence and source code")
    record = _verification_record(saved_protocol, expected_summary)
    verification_path = output / "verification.json"
    if verification_path.exists():
        if _read_json(verification_path) != record:
            raise ValueError("existing verification record differs from recomputed gates")
    else:
        _write_new(verification_path, _json_bytes(record))
    return {"status": record["status"], "output": _relative(output), "fresh_training_calls": 0, "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    result = _verify(output) if args.verify_only else _generate(output)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Build a current, read-only energy-contract matrix from existing evidence.

This audit deliberately stops at the source-to-export boundary.  It reads the
relocated 63-case HDF5 metadata, the latest source-semantics audit and the
latest WP4 exporter audit.  It does not train a model, open sealed labels or
launch a physical solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .multicycle_multistep import ROOT, write


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_energy_contract_matrix_20261203_r1"
DEFAULT_ARCHIVE_AUDIT = ROOT / "evidence/local_studies/hro_energy_boundary_20261124/audit.json"
DEFAULT_SOURCE_SEMANTICS = ROOT / "evidence/local_studies/hro_energy_source_semantics_20261202_r1/audit.json"
DEFAULT_EXPORT_AUDIT = ROOT / "evidence/local_studies/wp4_export_increment_20261202_r1/audit.json"
DEFAULT_DATASET = ROOT.parent.parent / "gx101r1/SciML/datasets/v12-learning-existing63-20260910"

REQUIRED_ARCHIVE_TRAJECTORIES = (
    "stage2_hold_exchange/time_local_s",
    "stage2_hold_exchange/mass_flow_t_kgps",
    "stage2_hold_exchange/pressure_pi_command_MPa_t",
    "stage2_hold_exchange/htf_T_in_t_K",
    "stage2_hold_exchange/htf_T_out_t_K",
    "stage2_hold_exchange/htf_internal_T_K_t",
    "stage4_cooldown_exchange/time_local_s",
    "stage4_cooldown_exchange/mass_flow_t_kgps",
    "stage4_cooldown_exchange/pressure_pi_command_MPa_t",
    "stage4_cooldown_exchange/htf_T_in_t_K",
    "stage4_cooldown_exchange/htf_T_out_t_K",
    "stage4_cooldown_exchange/htf_internal_T_K_t",
)

BOUNDARY_IDS = (
    "signed_mass_flow",
    "pressure_command",
    "port_temperature_ownership",
    "mechanical_work_boundary",
    "storage_decomposition",
    "restart_storage_ownership",
    "environment_heat",
    "independent_closure_residual",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative_or_absolute(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _dataset_value(handle: h5py.Group, path: str) -> np.ndarray:
    node: Any = handle
    for part in path.split("/"):
        node = node[part]
    return np.asarray(node[()])


def _archive_inventory(dataset_root: Path) -> dict[str, Any]:
    h5_path = dataset_root / "fields.h5"
    case_index = dataset_root / "case_index.csv"
    cycle_index = dataset_root / "cycle_index.csv"
    for path in (h5_path, case_index, cycle_index):
        if not path.is_file():
            raise FileNotFoundError(path)

    stage_counts = {"stage2_hold_exchange": 0, "stage4_cooldown_exchange": 0}
    trajectory_records = {
        path: {"present": 0, "finite": 0} for path in REQUIRED_ARCHIVE_TRAJECTORIES
    }
    cycle_count = 0
    with h5py.File(h5_path, "r") as handle:
        cases = sorted(handle["cases"].keys())
        if not cases:
            raise ValueError("archive contains no cases")
        for case_name in cases:
            cycles = sorted(handle[f"cases/{case_name}/cycles"].keys())
            cycle_count += len(cycles)
            for cycle_name in cycles:
                cycle = handle[f"cases/{case_name}/cycles/{cycle_name}"]
                for stage_name in stage_counts:
                    if stage_name not in cycle:
                        raise ValueError(f"missing {stage_name} in {case_name}/{cycle_name}")
                    stage_counts[stage_name] += 1
                for field_path in REQUIRED_ARCHIVE_TRAJECTORIES:
                    try:
                        values = _dataset_value(cycle, field_path)
                    except KeyError:
                        continue
                    trajectory_records[field_path]["present"] += 1
                    if values.size and np.issubdtype(values.dtype, np.number) and np.isfinite(values).all():
                        trajectory_records[field_path]["finite"] += 1

    return {
        "dataset_root": _relative_or_absolute(dataset_root),
        "case_count": len(cases),
        "cycle_count": cycle_count,
        "stage_presence": stage_counts,
        "required_trajectory_records": trajectory_records,
        "case_index_sha256": sha(case_index),
        "cycle_index_sha256": sha(cycle_index),
        "fields_h5_sha256": sha(h5_path),
    }


def _field_map(export_audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["name"]): row for row in export_audit["field_matrix"]}


def _boundary_matrix(
    archive_audit: dict[str, Any],
    source_semantics: dict[str, Any],
    export_audit: dict[str, Any],
) -> list[dict[str, Any]]:
    fields = archive_audit["contract_fields"]
    source = source_semantics["source_semantics"]
    exported = _field_map(export_audit)
    port_fields = (
        "stage2_sma_in_from_cold_T_K",
        "stage2_sma_out_to_hot_T_K",
        "stage4_sma_in_from_hot_T_K",
        "stage4_sma_out_to_chip_T_K",
    )

    return [
        {
            "id": "signed_mass_flow",
            "label": "Signed mass flow",
            "status": "values_present_sign_convention_open",
            "archive_paths": fields["realized_signed_mass_flow"]["archive_paths"],
            "hook_present": source["sma_htf_mass_flow_direction"]["hook_source_present"],
            "exporter_present": source["sma_htf_mass_flow_direction"]["exporter_source_present"],
            "archive_semantics_present": source["sma_htf_mass_flow_direction"]["archive_field_present"],
            "open_reason": "The realized trajectory is finite, but positive direction and stage convention are not exported.",
        },
        {
            "id": "pressure_command",
            "label": "Pressure command",
            "status": "values_present_command_semantics_open",
            "archive_paths": fields["pressure_command_trajectory"]["archive_paths"],
            "archive_value_present": True,
            "semantic_metadata_present": False,
            "open_reason": "The MPa-valued trajectory is archived, while the command meaning and sign convention remain undocumented.",
        },
        {
            "id": "port_temperature_ownership",
            "label": "Port-temperature ownership",
            "status": "values_present_owner_metadata_open",
            "archive_paths": fields["port_temperature_value"]["archive_paths"],
            "related_fields": list(port_fields),
            "hook_present": all(exported[name]["hook_present"] for name in port_fields),
            "exporter_present": all(exported[name]["exporter_present"] for name in port_fields),
            "archive_semantics_present": all(exported[name]["archive_present"] for name in port_fields),
            "open_reason": "Named inlet/outlet values exist, but the owning physical node and direction are not archived.",
        },
        {
            "id": "mechanical_work_boundary",
            "label": "Mechanical-work boundary",
            "status": "archive_identity_verified_system_boundary_open",
            "archive_paths": fields["mechanical_work"]["archive_paths"],
            "work_identity": archive_audit["work_identity"],
            "open_reason": "Stored work identities are exact, but the motor/electrical boundary is not defined by the archive contract.",
        },
        {
            "id": "storage_decomposition",
            "label": "Sensible/latent storage decomposition",
            "status": "aggregate_storage_only",
            "archive_paths": fields["sensible_storage"]["archive_paths"],
            "latent_storage": fields["latent_storage"],
            "open_reason": "Aggregate state energy is present; sensible, latent and capacity conventions are not separated.",
        },
        {
            "id": "restart_storage_ownership",
            "label": "Restart storage ownership",
            "status": "hook_only_export_missing",
            "archive_paths": fields["restart_storage_ownership"].get("archive_paths", []),
            "hook_present": source["pipe_energy_carryover_model"]["hook_source_present"],
            "exporter_present": source["pipe_energy_carryover_model"]["exporter_source_present"],
            "archive_semantics_present": source["pipe_energy_carryover_model"]["archive_field_present"],
            "open_reason": "The hook records a carryover model, but restart ownership is absent from the exported archive.",
        },
        {
            "id": "environment_heat",
            "label": "Ambient/environment heat",
            "status": "hook_only_export_missing",
            "archive_paths": fields["environment_heat"].get("archive_paths", []),
            "hook_present": source["Q_environment_J"]["hook_source_present"],
            "exporter_present": source["Q_environment_J"]["exporter_source_present"],
            "archive_semantics_present": source["Q_environment_J"]["archive_field_present"],
            "open_reason": "Environment heat is computed by the hook but is not in the exporter whitelist or archived HDF5.",
        },
        {
            "id": "independent_closure_residual",
            "label": "Independent signed closure residual",
            "status": "residual_present_independence_unproven",
            "archive_paths": fields["independent_signed_energy_residual"]["archive_paths"],
            "residual_alias_audit": archive_audit["residual_alias_audit"],
            "open_reason": "Residual channels are numerically aliased; an independently sourced signed residual is not verified.",
        },
    ]


def _build_summary(
    archive_audit_path: Path,
    source_semantics_path: Path,
    export_audit_path: Path,
    dataset_root: Path,
) -> dict[str, Any]:
    archive_audit = _json(archive_audit_path)
    source_semantics = _json(source_semantics_path)
    export_audit = _json(export_audit_path)
    inventory = _archive_inventory(dataset_root)

    if archive_audit["status"] != "completed_archived_energy_contract_reaudit":
        raise ValueError("unexpected archive-audit status")
    if source_semantics["status"] != "completed_energy_source_semantics_audit":
        raise ValueError("unexpected source-semantics status")
    if export_audit["status"] != "verified_wp4_export_increment_open":
        raise ValueError("unexpected WP4 export-audit status")
    if inventory["case_count"] != 63 or inventory["cycle_count"] != 63:
        raise ValueError("current archive inventory is not 63 cases / 63 cycles")
    if inventory["stage_presence"] != {"stage2_hold_exchange": 63, "stage4_cooldown_exchange": 63}:
        raise ValueError("stage coverage changed")
    if inventory["fields_h5_sha256"] != archive_audit["dataset"]["fields_h5_sha256"]:
        raise ValueError("HDF5 hash does not match the archived audit")
    if inventory["fields_h5_sha256"] != source_semantics["dataset_fields_h5_sha256"]:
        raise ValueError("HDF5 hash does not match the source-semantics audit")
    if inventory["fields_h5_sha256"] != export_audit["source_hashes"]["fields.h5"]:
        raise ValueError("HDF5 hash does not match the WP4 export audit")
    if export_audit["fresh_solver_calls"] != 0 or export_audit["fresh_training_calls"] != 0:
        raise ValueError("WP4 export audit reports unexpected computation")
    if source_semantics["fresh_solver_calls"] != 0:
        raise ValueError("source-semantics audit reports a solver call")

    boundaries = _boundary_matrix(archive_audit, source_semantics, export_audit)
    if {row["id"] for row in boundaries} != set(BOUNDARY_IDS):
        raise ValueError("energy boundary set changed")
    return {
        "status": "verified_current_read_only_energy_contract_matrix",
        "schema": "energy_contract_matrix_current_v1",
        "audit_date": "2026-12-03",
        "archive_inventory": inventory,
        "source_audits": {
            "archived_energy_contract": {
                "path": _relative_or_absolute(archive_audit_path),
                "sha256": sha(archive_audit_path),
            },
            "source_semantics": {
                "path": _relative_or_absolute(source_semantics_path),
                "sha256": sha(source_semantics_path),
            },
            "wp4_export_increment": {
                "path": _relative_or_absolute(export_audit_path),
                "sha256": sha(export_audit_path),
            },
        },
        "boundary_count": len(boundaries),
        "open_boundary_count": len(boundaries),
        "boundaries": boundaries,
        "adjacent_open_fields": export_audit["field_matrix"][9:],
        "work_identity": archive_audit["work_identity"],
        "residual_alias_audit": archive_audit["residual_alias_audit"],
        "operator_training_snapshot_boundary": archive_audit["operator_training_snapshots"],
        "energy_gate_passed": False,
        "autonomous_field_to_COP_claim": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": (
            "The current archive contains observed trajectories and arithmetic work identities, while the "
            "latest source/export audits still show missing semantic ownership and no independently sourced "
            "closure residual. This record closes the read-only audit step only; it does not open the "
            "autonomous field-to-energy gate."
        ),
    }


def _input_records(
    archive_audit_path: Path,
    source_semantics_path: Path,
    export_audit_path: Path,
    dataset_root: Path,
) -> dict[str, dict[str, str]]:
    paths = {
        "archived_energy_contract": archive_audit_path,
        "source_semantics": source_semantics_path,
        "wp4_export_increment": export_audit_path,
        "case_index.csv": dataset_root / "case_index.csv",
        "cycle_index.csv": dataset_root / "cycle_index.csv",
        "fields.h5": dataset_root / "fields.h5",
    }
    return {
        name: {"path": str(path.resolve()).replace("\\", "/"), "sha256": sha(path)}
        for name, path in paths.items()
    }


def run(
    archive_audit_path: Path = DEFAULT_ARCHIVE_AUDIT,
    source_semantics_path: Path = DEFAULT_SOURCE_SEMANTICS,
    export_audit_path: Path = DEFAULT_EXPORT_AUDIT,
    dataset_root: Path = DEFAULT_DATASET,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise FileExistsError("use a new current energy-contract matrix directory")
    archive_audit_path = archive_audit_path.resolve()
    source_semantics_path = source_semantics_path.resolve()
    export_audit_path = export_audit_path.resolve()
    dataset_root = dataset_root.resolve()
    inputs = _input_records(archive_audit_path, source_semantics_path, export_audit_path, dataset_root)

    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_current_energy_contract_matrix_audit",
        "schema": "energy_contract_matrix_current_v1",
        "inputs": inputs,
        "required_boundaries": list(BOUNDARY_IDS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_data_access": False,
        "energy_gate_passed": False,
    }
    write(output / "protocol.json", protocol)

    summary = _build_summary(archive_audit_path, source_semantics_path, export_audit_path, dataset_root)
    write(output / "summary.json", summary)

    verification = {
        "status": "verified_current_read_only_energy_contract_matrix",
        "protocol_sha256": sha(output / "protocol.json"),
        "summary_sha256": sha(output / "summary.json"),
        "checks": {
            "input_hashes_bound": True,
            "archive_case_count_63": summary["archive_inventory"]["case_count"] == 63,
            "archive_cycle_count_63": summary["archive_inventory"]["cycle_count"] == 63,
            "exchange_stage_count_126": sum(summary["archive_inventory"]["stage_presence"].values()) == 126,
            "all_required_trajectories_present_and_finite": all(
                value["present"] == 63 and value["finite"] == 63
                for value in summary["archive_inventory"]["required_trajectory_records"].values()
            ),
            "all_eight_boundaries_recorded": summary["boundary_count"] == 8,
            "energy_gate_closed": summary["energy_gate_passed"] is False,
            "autonomous_field_to_COP_claim_closed": summary["autonomous_field_to_COP_claim"] is False,
            "fresh_training_calls_zero": summary["fresh_training_calls"] == 0,
            "fresh_solver_calls_zero": summary["fresh_solver_calls"] == 0,
        },
    }
    if not all(verification["checks"].values()):
        raise ValueError("current energy-contract matrix verification failed")
    write(output / "verification.json", verification)
    return {
        "status": verification["status"],
        "case_count": summary["archive_inventory"]["case_count"],
        "exchange_stage_count": 126,
        "open_boundary_count": summary["open_boundary_count"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = output.resolve()
    protocol = _json(output / "protocol.json")
    summary = _json(output / "summary.json")
    verification = _json(output / "verification.json")
    inputs = protocol["inputs"]
    resolved = {
        name: Path(record["path"]) for name, record in inputs.items()
    }
    for name, record in inputs.items():
        path = resolved[name]
        if sha(path) != record["sha256"]:
            raise ValueError(f"input hash changed: {name}")
    rebuilt = _build_summary(
        resolved["archived_energy_contract"],
        resolved["source_semantics"],
        resolved["wp4_export_increment"],
        resolved["fields.h5"].parent,
    )
    if summary != rebuilt:
        raise ValueError("current energy-contract summary does not replay")
    if verification["protocol_sha256"] != sha(output / "protocol.json"):
        raise ValueError("protocol hash mismatch")
    if verification["summary_sha256"] != sha(output / "summary.json"):
        raise ValueError("summary hash mismatch")
    if not all(verification["checks"].values()):
        raise ValueError("verification record contains a failed check")
    return {
        "status": verification["status"],
        "case_count": summary["archive_inventory"]["case_count"],
        "exchange_stage_count": 126,
        "open_boundary_count": summary["open_boundary_count"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-audit", type=Path, default=DEFAULT_ARCHIVE_AUDIT)
    parser.add_argument("--source-semantics", type=Path, default=DEFAULT_SOURCE_SEMANTICS)
    parser.add_argument("--export-audit", type=Path, default=DEFAULT_EXPORT_AUDIT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(
        args.archive_audit,
        args.source_semantics,
        args.export_audit,
        args.dataset_root,
        args.output,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

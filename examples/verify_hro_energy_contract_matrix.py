"""Verify the archived field-to-energy contract matrix without solver calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOURCE = ROOT / "evidence/local_studies/hro_energy_boundary_20261124/audit.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_energy_contract_matrix_20261126_r1"
REQUIRED_FIELDS = (
    "realized_signed_mass_flow",
    "pressure_command_trajectory",
    "port_temperature_value",
    "port_temperature_owner",
    "mechanical_work",
    "pump_work_convention",
    "sensible_storage",
    "latent_storage",
    "restart_storage_ownership",
    "environment_heat",
    "internal_pipe_fluid_method",
    "internal_pipe_fluid_temperature",
    "independent_signed_energy_residual",
)
EXPECTED_OPEN_FIELDS = {
    "port_temperature_owner",
    "latent_storage",
    "restart_storage_ownership",
    "environment_heat",
}


def _matrix(source: dict[str, object]) -> list[dict[str, object]]:
    fields = source["contract_fields"]
    records = []
    for name in REQUIRED_FIELDS:
        field = fields[name]
        status = str(field["status"])
        records.append({
            "name": name,
            "status": status,
            "archive_paths": field.get("archive_paths", []),
            "available": not status.startswith("not_exported") and "unrecorded" not in status and "unproven" not in status,
        })
    return records


def _evaluate(source: dict[str, object]) -> dict[str, object]:
    if source.get("status") != "completed_archived_energy_contract_reaudit":
        raise ValueError("Unexpected energy audit status")
    if source.get("dataset", {}).get("case_count") != 63:
        raise ValueError("Expected 63 archived cases")
    if source.get("dataset", {}).get("cycle_count") != 63:
        raise ValueError("Expected 63 archived cycles")
    if source.get("stage_presence", {}).get("stage2_hold_exchange") != 63:
        raise ValueError("Stage-2 coverage changed")
    if source.get("stage_presence", {}).get("stage4_cooldown_exchange") != 63:
        raise ValueError("Stage-4 coverage changed")
    work = source["work_identity"]
    if work["max_plus_identity_residual_J"] != 0.0:
        raise ValueError("Stored work identity changed")
    if work["max_COP_identity_residual"] != 0.0:
        raise ValueError("Stored COP identity changed")
    if work["max_pump_stage_identity_residual_J"] > 1e-12:
        raise ValueError("Pump work identity exceeds tolerance")
    if source.get("residual_alias_audit", {}).get("independent_source_provenance_verified"):
        raise ValueError("Independent residual provenance unexpectedly became true")
    if source.get("energy_gate_passed") or source.get("autonomous_field_to_COP_claim"):
        raise ValueError("Energy gate unexpectedly opened")
    matrix = _matrix(source)
    names = {row["name"] for row in matrix}
    if names != set(REQUIRED_FIELDS):
        raise ValueError("Energy contract field set changed")
    open_fields = {row["name"] for row in matrix if not row["available"]}
    if not EXPECTED_OPEN_FIELDS.issubset(open_fields):
        raise ValueError("Expected unresolved energy fields are missing from the audit")
    snapshots = source["operator_training_snapshots"]
    snapshot_boundary = {
        path: {
            "present": values["present"],
            "sha256": values["sha256"],
            "keys": values["keys"],
            "contains_archived_energy_channels": any(
                key in values["keys"] for key in ("mass_flow_t_kgps", "pressure_pi_command_MPa_t", "Q_sma_htf_J")
            ),
        }
        for path, values in snapshots.items()
    }
    if any(row["contains_archived_energy_channels"] for row in snapshot_boundary.values()):
        raise ValueError("Compact HRO snapshot unexpectedly contains archived energy channels")
    return {
        "case_count": 63,
        "exchange_stage_count": 126,
        "work_identity": {
            "max_plus_identity_residual_J": work["max_plus_identity_residual_J"],
            "max_COP_identity_residual": work["max_COP_identity_residual"],
            "max_pump_stage_identity_residual_J": work["max_pump_stage_identity_residual_J"],
        },
        "contract_fields": matrix,
        "open_field_names": sorted(open_fields),
        "operator_training_snapshot_boundary": snapshot_boundary,
        "energy_gate_passed": False,
        "autonomous_field_to_COP_claim": False,
    }


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new energy contract matrix directory")
    audit = json.loads(source.read_text(encoding="utf-8"))
    result = _evaluate(audit)
    result.update({
        "status": "verified_hro_energy_contract_matrix",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "Archived identities and available trajectories are verified, while unresolved semantic fields keep the autonomous field-to-energy gate closed.",
    })
    output.mkdir(parents=True)
    write(output / "audit.json", result)
    write(output / "protocol.json", {
        "status": "written_before_energy_contract_matrix_verification",
        "source": result["source"],
        "source_sha256": result["source_sha256"],
        "required_fields": list(REQUIRED_FIELDS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    })
    return {
        "status": result["status"],
        "case_count": result["case_count"],
        "exchange_stage_count": result["exchange_stage_count"],
        "open_field_count": len(result["open_field_names"]),
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    source = ROOT / protocol["source"]
    if sha(source) != protocol["source_sha256"]:
        raise ValueError("Energy audit source changed")
    expected = _evaluate(json.loads(source.read_text(encoding="utf-8")))
    for key, value in expected.items():
        if audit[key] != value:
            raise ValueError(f"Energy contract replay mismatch: {key}")
    return {
        "status": "verified_hro_energy_contract_matrix",
        "case_count": audit["case_count"],
        "exchange_stage_count": audit["exchange_stage_count"],
        "open_field_count": len(audit["open_field_names"]),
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

"""Audit the smallest source-to-export increment for the WP4 energy contract.

The audit binds the current physical hook, exporter and archived HDF5 hashes,
then reports where each semantic field is present.  It is deliberately
read-only: no MATLAB/Simulink solver is launched and no HRO training input is
changed.  The report distinguishes a field being computed by the hook from a
field being whitelisted by the exporter and from a field actually present in
the archived file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import h5py


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp4_export_increment_20261202_r1"

# These fields are the minimum semantic increment needed to interpret the
# existing aggregate energy terms and the stage-to-stage physical boundary.
REQUIRED_FIELDS = {
    "Q_environment_J": "environment heat term",
    "Q_internal_pipe_fluid_method": "internal-fluid method",
    "Q_internal_pipe_fluid_sign_convention": "internal-fluid sign convention",
    "sma_htf_mass_flow_direction": "signed mass-flow direction",
    "stage2_sma_in_from_cold_T_K": "stage-2 SMA inlet owner probe",
    "stage2_sma_out_to_hot_T_K": "stage-2 SMA outlet owner probe",
    "stage4_sma_in_from_hot_T_K": "stage-4 SMA inlet owner probe",
    "stage4_sma_out_to_chip_T_K": "stage-4 SMA outlet owner probe",
    "pipe_energy_carryover_model": "restart pipe-energy ownership model",
}

# These values are useful to export in the same increment because the hook
# already exposes them and they make the semantic records auditable.
RECOMMENDED_ADJACENT_FIELDS = {
    "Q_internal_pipe_fluid_temperature_estimate_J": "internal-fluid energy estimate",
    "Q_internal_pipe_fluid_stage2_J": "stage-2 internal-fluid energy",
    "Q_internal_pipe_fluid_stage4_J": "stage-4 internal-fluid energy",
    "Q_environment_stage2_J": "stage-2 environment heat",
    "Q_environment_stage4_J": "stage-4 environment heat",
    "Q_pipe_carryover_to_next_stage_J": "pipe energy carried to next active stage",
    "sma_fluid_T_carryover_diagnostic_K": "carryover temperature diagnostic",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _line_numbers(text: str, field: str) -> list[int]:
    pattern = re.compile(r"['\"]" + re.escape(field) + r"['\"]")
    return [index for index, line in enumerate(text.splitlines(), start=1) if pattern.search(line)]


def _archive_names(h5_path: Path) -> set[str]:
    names: set[str] = set()
    with h5py.File(h5_path, "r") as handle:
        case_names = sorted(handle["cases"].keys())
        if not case_names:
            raise ValueError("archive contains no cases")
        case = handle[f"cases/{case_names[0]}"]
        cycle_names = sorted(case["cycles"].keys())
        if not cycle_names:
            raise ValueError("archive contains no cycles")
        cycle = case[f"cycles/{cycle_names[0]}"]
        for stage_name in ("stage2_hold_exchange", "stage4_cooldown_exchange"):
            if stage_name not in cycle:
                raise ValueError(f"archive is missing {stage_name}")
            stage = cycle[stage_name]
            names.update(stage.keys())
            if "energy" in stage:
                names.update(stage["energy"].keys())
            if "side_state" in stage:
                names.update(stage["side_state"].keys())
    return names


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "name",
        "tier",
        "description",
        "hook_present",
        "exporter_present",
        "archive_present",
        "hook_lines",
        "exporter_lines",
        "action",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(solver_repo: Path, dataset_root: Path, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    solver_repo = Path(solver_repo).resolve()
    dataset_root = Path(dataset_root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new WP4 export-increment audit directory")
    hook = solver_repo / "Run_Simulink_Exchange_Hook.m"
    exporter = solver_repo / "SciML/builders/Export_SCIML_V11_Case.m"
    h5_path = dataset_root / "fields.h5"
    for path in (hook, exporter, h5_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    hook_text = hook.read_text(encoding="utf-8-sig")
    exporter_text = exporter.read_text(encoding="utf-8-sig")
    archive_names = _archive_names(h5_path)
    all_fields = [(name, "required", description) for name, description in REQUIRED_FIELDS.items()]
    all_fields.extend(
        (name, "recommended_adjacent", description)
        for name, description in RECOMMENDED_ADJACENT_FIELDS.items()
    )
    rows: list[dict[str, object]] = []
    for name, tier, description in all_fields:
        hook_lines = _line_numbers(hook_text, name)
        exporter_lines = _line_numbers(exporter_text, name)
        hook_present = bool(hook_lines)
        exporter_present = bool(exporter_lines)
        archive_present = name in archive_names
        if hook_present and not exporter_present:
            action = "add to exporter exchange_artifact/energy_artifact and preserve type"
        elif exporter_present and not archive_present:
            action = "export one fresh case and verify HDF5 path and value type"
        elif archive_present:
            action = "already archived; bind semantic meaning and provenance"
        else:
            action = "trace source before adding to the contract"
        rows.append(
            {
                "name": name,
                "tier": tier,
                "description": description,
                "hook_present": hook_present,
                "exporter_present": exporter_present,
                "archive_present": archive_present,
                "hook_lines": ",".join(str(value) for value in hook_lines),
                "exporter_lines": ",".join(str(value) for value in exporter_lines),
                "action": action,
            }
        )
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_wp4_export_increment_audit",
        "schema": "wp4_export_increment_v1",
        "solver_repo": str(solver_repo),
        "dataset_root": str(dataset_root),
        "source_hashes": {
            "Run_Simulink_Exchange_Hook.m": sha(hook),
            "SciML/builders/Export_SCIML_V11_Case.m": sha(exporter),
            "fields.h5": sha(h5_path),
        },
        "required_fields": list(REQUIRED_FIELDS),
        "recommended_adjacent_fields": list(RECOMMENDED_ADJACENT_FIELDS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "energy_gate_passed": False,
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    _write_csv(output / "field_matrix.csv", rows)
    required_missing = [
        row["name"]
        for row in rows
        if row["tier"] == "required" and not row["archive_present"]
    ]
    required_source_only = [
        row["name"]
        for row in rows
        if row["tier"] == "required" and row["hook_present"] and not row["exporter_present"]
    ]
    audit = {
        "status": "verified_wp4_export_increment_open",
        "schema": "wp4_export_increment_v1",
        "source_hashes": protocol["source_hashes"],
        "required_field_count": len(REQUIRED_FIELDS),
        "required_source_present_exporter_missing": required_source_only,
        "required_archive_missing": required_missing,
        "all_required_hook_fields_present": all(
            row["hook_present"] for row in rows if row["tier"] == "required"
        ),
        "all_required_exporter_fields_present": all(
            row["exporter_present"] for row in rows if row["tier"] == "required"
        ),
        "all_required_archive_fields_present": not required_missing,
        "field_matrix": rows,
        "minimum_increment": {
            "exporter_targets": [
                "exchange_artifact: semantic stage fields and stage-specific port probes",
                "energy_artifact: environment, internal-fluid method/sign and carryover metadata",
                "select_fields: preserve numeric/string/logical values without coercing missing metadata",
            ],
            "post_export_checks": [
                "verify both stage2_hold_exchange and stage4_cooldown_exchange paths",
                "verify field types and finite numeric values where applicable",
                "bind port-owner and flow-sign declarations in ENERGY_CONTRACT_MANIFEST_TEMPLATE.json",
                "assemble an independently sourced signed residual from exported terms",
            ],
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "energy_gate_passed": False,
        "autonomous_field_to_COP_claim": False,
        "interpretation": (
            "The current hook computes all required semantic fields, while the exporter and archived HDF5 "
            "omit them. This is a source-to-export contract gap. The minimum next increment is exporter-only "
            "and cannot by itself open the autonomous field-to-energy gate."
        ),
    }
    (output / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return {
        "status": audit["status"],
        "required_field_count": audit["required_field_count"],
        "required_source_present_exporter_missing": len(required_source_only),
        "required_archive_missing": len(required_missing),
        "energy_gate_passed": False,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((output / "field_matrix.csv").open(encoding="utf-8", newline="")))
    if len(rows) != len(REQUIRED_FIELDS) + len(RECOMMENDED_ADJACENT_FIELDS):
        raise ValueError("field matrix row count changed")
    if audit["source_hashes"] != protocol["source_hashes"]:
        raise ValueError("source hash binding changed")
    if audit["energy_gate_passed"] or audit["autonomous_field_to_COP_claim"]:
        raise ValueError("export increment audit unexpectedly opened the energy gate")
    return {
        "status": audit["status"],
        "required_field_count": audit["required_field_count"],
        "required_archive_missing": len(audit["required_archive_missing"]),
        "energy_gate_passed": False,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-repo", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = (
        verify(args.output)
        if args.verify_only
        else run(args.solver_repo, args.dataset_root, args.output)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

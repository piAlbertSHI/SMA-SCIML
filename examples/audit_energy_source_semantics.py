"""Audit source-level energy semantics against the archived export contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py


SOURCE_REQUIREMENTS = {
    "Q_environment_J": "environment heat term",
    "Q_internal_pipe_fluid_method": "internal-fluid method",
    "Q_internal_pipe_fluid_sign_convention": "internal-fluid sign convention",
    "sma_htf_mass_flow_direction": "flow direction",
    "stage2_sma_in_from_cold_T_K": "stage-2 port owner",
    "stage4_sma_in_from_hot_T_K": "stage-4 port owner",
    "pipe_energy_carryover_model": "restart pipe-energy ownership",
}
EXPORT_ENERGY_NAMES = {
    "Q_sma_state_J",
    "Q_sma_htf_J",
    "Q_internal_pipe_fluid_J",
    "Q_hot_end_official_J",
    "Q_cold_end_official_J",
    "official_system_energy_residual_J",
    "system_energy_residual_J",
    "energy_residual_J",
    "Q_stage4_CHEX_energy_residual_J",
    "simscape_cold_sink_pipe_first_law_residual_J",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(solver_repo: Path, dataset_root: Path, output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new source-semantics audit directory: {output}")
    hook = solver_repo / "Run_Simulink_Exchange_Hook.m"
    exporter = solver_repo / "SciML/builders/Export_SCIML_V11_Case.m"
    h5_path = dataset_root / "fields.h5"
    for path in (hook, exporter, h5_path):
        if not path.exists():
            raise FileNotFoundError(path)
    hook_text = hook.read_text(encoding="utf-8-sig")
    exporter_text = exporter.read_text(encoding="utf-8-sig")
    with h5py.File(h5_path, "r") as handle:
        first_case = sorted(handle["cases"].keys())[0]
        first_cycle = handle[f"cases/{first_case}/cycles/cycle_001"]
        exported_energy = set(first_cycle["stage2_hold_exchange"]["energy"].keys())
        exported_stage = set(first_cycle["stage2_hold_exchange"].keys())

    source_presence = {name: name in hook_text for name in SOURCE_REQUIREMENTS}
    exporter_presence = {name: name in exporter_text for name in SOURCE_REQUIREMENTS}
    archive_presence = {
        name: name in exported_energy or name in exported_stage for name in SOURCE_REQUIREMENTS
    }
    source_only = [name for name in SOURCE_REQUIREMENTS if source_presence[name] and not archive_presence[name]]
    report = {
        "status": "completed_energy_source_semantics_audit",
        "source_hashes": {
            "Run_Simulink_Exchange_Hook.m": sha(hook),
            "SciML/builders/Export_SCIML_V11_Case.m": sha(exporter),
        },
        "dataset_fields_h5_sha256": sha(h5_path),
        "source_semantics": {
            name: {
                "description": description,
                "hook_source_present": source_presence[name],
                "exporter_source_present": exporter_presence[name],
                "archive_field_present": archive_presence[name],
            }
            for name, description in SOURCE_REQUIREMENTS.items()
        },
        "archived_energy_names": sorted(exported_energy),
        "exporter_energy_names_in_audit": sorted(EXPORT_ENERGY_NAMES),
        "source_present_archive_missing": source_only,
        "interpretation": "The physical hook records semantic terms and topology metadata, while the current exporter whitelist omits them from the archived HDF5. This is an export-contract gap and does not prove that the archived residuals are independently sourced.",
        "future_export_fields": sorted(SOURCE_REQUIREMENTS),
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-repo", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.solver_repo, args.dataset_root, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

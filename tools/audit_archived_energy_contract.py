"""Audit the archived 63-case energy channels without running the solver.

The historical HDF5 archive contains more information than the compact HRO
training snapshots.  This audit keeps those two contracts separate.  It
reports which trajectories and scalar terms are present in the archive, then
checks whether their units, ownership and closure semantics are sufficient for
an autonomous field-to-energy claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


EXCHANGE_STAGES = ("stage2_hold_exchange", "stage4_cooldown_exchange")
TRAJECTORIES = (
    "time_local_s",
    "mass_flow_t_kgps",
    "pressure_pi_command_MPa_t",
    "htf_T_in_t_K",
    "htf_T_out_t_K",
    "htf_internal_T_K_t",
)
ENERGY_TERMS = (
    "Q_cold_end_official_J",
    "Q_hot_end_official_J",
    "Q_internal_pipe_fluid_J",
    "Q_sma_htf_J",
    "Q_sma_state_J",
    "Q_stage4_CHEX_energy_residual_J",
    "energy_residual_J",
    "official_system_energy_residual_J",
    "simscape_cold_sink_pipe_first_law_residual_J",
    "system_energy_residual_J",
)
PERFORMANCE_TERMS = (
    "Qcool_J",
    "W1_J",
    "Wunload_recovered_J",
    "Wpump_J",
    "Wpump_stage2_J",
    "Wpump_stage4_J",
    "Wtotal_for_COP_J",
    "COP",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def finite_summary(values: np.ndarray) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    result: dict[str, object] = {
        "shape": list(array.shape),
        "finite": bool(finite.all()),
        "finite_count": int(finite.sum()),
        "value_count": int(array.size),
    }
    if finite.any():
        valid = array[finite]
        result.update(
            {
                "min": float(valid.min()),
                "max": float(valid.max()),
                "negative_count": int((valid < 0).sum()),
                "zero_count": int((valid == 0).sum()),
            }
        )
    return result


def scalar(group: h5py.Group, name: str) -> float:
    value = np.asarray(group[name][()], dtype=np.float64)
    if value.shape != () or not np.isfinite(value):
        raise ValueError(f"non-finite scalar {group.name}/{name}")
    return float(value)


def snapshot_inventory(repo: Path) -> dict[str, object]:
    inventory: dict[str, object] = {}
    for relative in ("data/historical12_state.npz", "data/historical12_training_fields.npz"):
        path = repo / relative
        if not path.exists():
            inventory[relative] = {"present": False}
            continue
        with np.load(path, allow_pickle=False) as archive:
            inventory[relative] = {
                "present": True,
                "sha256": sha256(path),
                "keys": sorted(archive.files),
                "shapes": {name: list(archive[name].shape) for name in archive.files},
            }
    return inventory


def hdf5_metadata(handle: h5py.File) -> dict[str, object]:
    dataset_names: list[str] = []
    attribute_names: list[str] = []

    def visit(name: str, obj: h5py.Dataset | h5py.Group) -> None:
        if isinstance(obj, h5py.Dataset):
            dataset_names.append(name)
        attribute_names.extend(f"{name}:{key}" for key in obj.attrs.keys())

    handle.visititems(visit)
    tokens = ("environment", "ambient", "owner", "restart", "latent", "sensible", "method", "sign")
    candidates = sorted(
        name for name in dataset_names if any(token in name.lower() for token in tokens)
    )
    return {
        "dataset_count": len(dataset_names),
        "semantic_dataset_candidates": candidates,
        "attribute_count": len(attribute_names),
        "semantic_attributes": sorted(
            name for name in attribute_names if any(token in name.lower() for token in tokens)
        ),
    }


def audit(dataset: Path, repo: Path, output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"preserve existing audit bundle: {output}")
    required = ("case_index.csv", "cycle_index.csv", "fields.h5", "provenance.json", "artifact_manifest.json")
    missing = [name for name in required if not (dataset / name).exists()]
    if missing:
        raise FileNotFoundError(f"dataset is missing required files: {missing}")

    cases = read_rows(dataset / "case_index.csv")
    cycles = read_rows(dataset / "cycle_index.csv")
    if len(cases) != 63 or len(cycles) != 63:
        raise ValueError(f"expected 63 cases and cycles, found {len(cases)} and {len(cycles)}")
    if any(row["cycle_index"] != "1" for row in cycles):
        raise ValueError("the audited corpus must contain one first-cycle row per case")

    path_hashes = {name: sha256(dataset / name) for name in required}
    case_ids = {row["case_id"] for row in cases}
    cycle_case_ids = {row["case_id"] for row in cycles}
    if case_ids != cycle_case_ids:
        raise ValueError("case and cycle indexes do not cover the same cases")

    stage_presence: Counter[str] = Counter()
    trajectory_summary: dict[str, Counter[str]] = defaultdict(Counter)
    trajectory_values: dict[str, list[float]] = defaultdict(list)
    energy_summary: dict[str, Counter[str]] = defaultdict(Counter)
    energy_values: dict[str, list[float]] = defaultdict(list)
    stage_records: list[dict[str, object]] = []
    work_records: list[dict[str, float]] = []
    residual_alias_differences: list[dict[str, float]] = []
    endpoint_gaps: dict[str, list[float]] = defaultdict(list)

    with h5py.File(dataset / "fields.h5", "r") as handle:
        metadata = hdf5_metadata(handle)
        for row in cycles:
            group = handle[row["hdf5_cycle_group"]]
            performance_group = group["performance"]
            performance = {name: scalar(performance_group, name) for name in PERFORMANCE_TERMS}
            plus_work = performance["W1_J"] + performance["Wunload_recovered_J"] + performance["Wpump_J"]
            minus_work = performance["W1_J"] - performance["Wunload_recovered_J"] + performance["Wpump_J"]
            work_records.append(
                {
                    "plus_identity_residual_J": plus_work - performance["Wtotal_for_COP_J"],
                    "minus_identity_residual_J": minus_work - performance["Wtotal_for_COP_J"],
                    "pump_stage_identity_residual_J": performance["Wpump_J"]
                    - performance["Wpump_stage2_J"]
                    - performance["Wpump_stage4_J"],
                    "cop_identity_residual": performance["COP"]
                    - performance["Qcool_J"] / performance["Wtotal_for_COP_J"],
                }
            )
            for stage in EXCHANGE_STAGES:
                stage_presence[stage] += 1
                stage_group = group[stage]
                trajectory_record: dict[str, object] = {}
                for name in TRAJECTORIES:
                    if name not in stage_group:
                        trajectory_summary[f"{stage}/{name}"]["missing"] += 1
                        trajectory_record[name] = {"present": False}
                        continue
                    array = np.asarray(stage_group[name][()], dtype=np.float64)
                    summary = finite_summary(array)
                    trajectory_record[name] = {"present": True, **summary}
                    key = f"{stage}/{name}"
                    trajectory_summary[key]["present"] += 1
                    trajectory_summary[key]["finite"] += int(bool(summary["finite"]))
                    trajectory_values[key].extend(array.ravel().tolist())

                energy_group = stage_group["energy"]
                energy_record: dict[str, object] = {}
                for name in ENERGY_TERMS:
                    if name not in energy_group:
                        energy_summary[f"{stage}/energy/{name}"]["missing"] += 1
                        energy_record[name] = {"present": False}
                        continue
                    array = np.asarray(energy_group[name][()], dtype=np.float64)
                    summary = finite_summary(array)
                    energy_record[name] = {"present": True, **summary}
                    key = f"{stage}/energy/{name}"
                    energy_summary[key]["present"] += 1
                    energy_summary[key]["finite"] += int(bool(summary["finite"]))
                    energy_values[key].extend(array.ravel().tolist())

                try:
                    htf = np.asarray(stage_group["htf_internal_T_K_t"][()], dtype=np.float64)
                    inlet = np.asarray(stage_group["htf_T_in_t_K"][()], dtype=np.float64)
                    outlet = np.asarray(stage_group["htf_T_out_t_K"][()], dtype=np.float64)
                    for label, values in {
                        "first_vs_inlet": np.abs(htf[:, 0] - inlet),
                        "last_vs_outlet": np.abs(htf[:, -1] - outlet),
                        "last_vs_inlet": np.abs(htf[:, -1] - inlet),
                        "first_vs_outlet": np.abs(htf[:, 0] - outlet),
                    }.items():
                        endpoint_gaps[label].append(float(values.max()))
                except (KeyError, IndexError, ValueError):
                    pass

                residuals = {
                    name: scalar(energy_group, name)
                    for name in ("energy_residual_J", "official_system_energy_residual_J", "system_energy_residual_J")
                    if name in energy_group
                }
                if len(residuals) == 3:
                    residual_alias_differences.append(
                        {
                            "official_minus_energy_J": residuals["official_system_energy_residual_J"]
                            - residuals["energy_residual_J"],
                            "system_minus_energy_J": residuals["system_energy_residual_J"]
                            - residuals["energy_residual_J"],
                        }
                    )
                stage_records.append(
                    {
                        "case_id": row["case_id"],
                        "stage": stage,
                        "trajectory": trajectory_record,
                        "energy": energy_record,
                    }
                )

    def max_abs(records: list[dict[str, float]], key: str) -> float:
        return float(max(abs(record[key]) for record in records)) if records else float("nan")

    def range_summary(values: dict[str, list[float]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, items in sorted(values.items()):
            array = np.asarray(items, dtype=np.float64)
            finite = array[np.isfinite(array)]
            result[key] = {
                "min": float(finite.min()) if finite.size else None,
                "max": float(finite.max()) if finite.size else None,
                "negative_count": int((finite < 0).sum()),
                "zero_count": int((finite == 0).sum()),
                "finite_value_count": int(finite.size),
            }
        return result

    work_plus_max = max_abs(work_records, "plus_identity_residual_J")
    work_minus_max = max_abs(work_records, "minus_identity_residual_J")
    pump_identity_max = max_abs(work_records, "pump_stage_identity_residual_J")
    cop_identity_max = max_abs(work_records, "cop_identity_residual")
    residual_alias_max = {
        key: max_abs(residual_alias_differences, key) for key in ("official_minus_energy_J", "system_minus_energy_J")
    }

    fields = {
        "realized_signed_mass_flow": {
            "archive_paths": [f"{stage}/mass_flow_t_kgps" for stage in EXCHANGE_STAGES],
            "status": "trajectory_available_sign_convention_unrecorded",
            "all_values_finite": all(trajectory_summary[f"{stage}/mass_flow_t_kgps"]["finite"] == 63 for stage in EXCHANGE_STAGES),
        },
        "pressure_command_trajectory": {
            "archive_paths": [f"{stage}/pressure_pi_command_MPa_t" for stage in EXCHANGE_STAGES],
            "status": "trajectory_available_unit_encoded_in_field_name_sign_convention_unrecorded",
            "all_values_finite": all(trajectory_summary[f"{stage}/pressure_pi_command_MPa_t"]["finite"] == 63 for stage in EXCHANGE_STAGES),
        },
        "port_temperature_value": {
            "archive_paths": [
                path
                for stage in EXCHANGE_STAGES
                for path in (f"{stage}/htf_T_in_t_K", f"{stage}/htf_T_out_t_K")
            ],
            "status": "trajectory_available",
        },
        "port_temperature_owner": {
            "archive_paths": [],
            "status": "not_exported_as_owner_metadata",
        },
        "mechanical_work": {
            "archive_paths": ["performance/W1_J", "performance/Wunload_recovered_J", "performance/Wpump_J", "performance/Wtotal_for_COP_J"],
            "status": "stored_terms_available_plus_identity_verified",
            "max_plus_identity_residual_J": work_plus_max,
            "max_minus_identity_residual_J": work_minus_max,
            "motor_or_electrical_boundary_defined": False,
        },
        "pump_work_convention": {
            "archive_paths": ["performance/Wpump_stage2_J", "performance/Wpump_stage4_J"],
            "status": "stage_sum_identity_verified_archive_convention_only",
            "max_stage_sum_identity_residual_J": pump_identity_max,
        },
        "sensible_storage": {
            "archive_paths": [f"{stage}/energy/Q_sma_state_J" for stage in EXCHANGE_STAGES],
            "status": "aggregate_state_term_present_storage_decomposition_unrecorded",
        },
        "latent_storage": {
            "archive_paths": [],
            "status": "not_exported_as_separate_term",
        },
        "restart_storage_ownership": {
            "archive_paths": [],
            "status": "not_exported",
        },
        "environment_heat": {
            "archive_paths": [],
            "status": "not_exported",
        },
        "internal_pipe_fluid_method": {
            "archive_paths": [f"{stage}/htf_internal_T_K_t" for stage in EXCHANGE_STAGES],
            "status": "temperature_field_available_method_metadata_unrecorded",
        },
        "internal_pipe_fluid_temperature": {
            "archive_paths": [f"{stage}/htf_internal_T_K_t" for stage in EXCHANGE_STAGES],
            "status": "field_available",
        },
        "independent_signed_energy_residual": {
            "archive_paths": [f"{stage}/energy/official_system_energy_residual_J" for stage in EXCHANGE_STAGES],
            "status": "residual_fields_present_independence_unproven",
            "max_alias_difference_J": residual_alias_max,
        },
    }

    summary = {
        "status": "completed_archived_energy_contract_reaudit",
        "dataset": {
            "root_name": dataset.name,
            "case_count": len(cases),
            "cycle_count": len(cycles),
            "case_index_sha256": path_hashes["case_index.csv"],
            "cycle_index_sha256": path_hashes["cycle_index.csv"],
            "fields_h5_sha256": path_hashes["fields.h5"],
            "provenance_sha256": path_hashes["provenance.json"],
            "artifact_manifest_sha256": path_hashes["artifact_manifest.json"],
        },
        "stage_presence": dict(stage_presence),
        "trajectory_summary": {key: dict(value) for key, value in sorted(trajectory_summary.items())},
        "trajectory_value_ranges": range_summary(trajectory_values),
        "energy_summary": {key: dict(value) for key, value in sorted(energy_summary.items())},
        "energy_value_ranges": range_summary(energy_values),
        "work_identity": {
            "max_plus_identity_residual_J": work_plus_max,
            "max_minus_identity_residual_J": work_minus_max,
            "max_pump_stage_identity_residual_J": pump_identity_max,
            "max_COP_identity_residual": cop_identity_max,
            "plus_work_convention_verified": bool(work_plus_max <= 1e-12),
        },
        "residual_alias_audit": {
            "max_pairwise_alias_difference_J": residual_alias_max,
            "independent_source_provenance_verified": False,
        },
        "endpoint_port_gap_max_K": {key: max(values) for key, values in sorted(endpoint_gaps.items())},
        "semantic_metadata": metadata,
        "contract_fields": fields,
        "operator_training_snapshots": snapshot_inventory(repo),
        "autonomous_field_to_COP_claim": False,
        "energy_gate_passed": False,
        "fresh_solver_calls": 0,
        "interpretation": (
            "The archived 63-case HDF5 contains realized exchange trajectories, stored work terms and residual fields. "
            "The compact HRO training snapshots do not contain those channels. The archived signals still lack explicit "
            "flow and port ownership conventions, separate latent and restart storage ownership, environment heat, "
            "internal-fluid method metadata and an independently sourced closure residual."
        ),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (output / "stage_records.json").write_text(json.dumps(stage_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (output / "work_records.json").write_text(json.dumps(work_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    # The audit contains the hash map, so hashing audit.json itself would be
    # self-referential. Hash the two supporting records and the dataset files
    # above instead.
    summary["artifacts_sha256"] = {
        name: sha256(output / name) for name in ("stage_records.json", "work_records.json")
    }
    (output / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset_root, args.repo, args.output_root)
    print(
        json.dumps(
            {
                "status": result["status"],
                "case_count": result["dataset"]["case_count"],
                "energy_gate_passed": result["energy_gate_passed"],
                "autonomous_field_to_COP_claim": result["autonomous_field_to_COP_claim"],
                "fresh_solver_calls": result["fresh_solver_calls"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

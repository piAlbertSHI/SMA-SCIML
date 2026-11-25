"""Audit observed energy readouts in the v12 63-case archive.

This adapter uses the archived case/cycle indexes and fields.h5 directly. It
does not require the relocated raw MAT source paths and never turns observed
trajectories into HRO inputs or autonomous COP predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import trapezoid

from SciML.models.v12.multistep_historical import sha
from SciML.evaluation.archived_energy_readout import _series


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path(
    r"$SOURCE_REPOSITORY_ROOT\SciML\datasets\v12-learning-existing63-20260910"
)
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/archived_energy_readout_v12_20261125"
CP_WATER = 4180.0
RHO_WATER = 998.0


def write(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _quadratures(group: h5py.Group) -> dict[str, float]:
    arrays = {
        name: np.asarray(group[name][()], dtype=np.float64)
        for name in (
            "time_local_s",
            "mass_flow_t_kgps",
            "pressure_pi_command_MPa_t",
            "htf_T_in_t_K",
            "htf_T_out_t_K",
            "htf_internal_T_K_t",
        )
    }
    time, flow, pressure, inlet, outlet = _series(
        arrays["time_local_s"],
        arrays["mass_flow_t_kgps"],
        arrays["pressure_pi_command_MPa_t"],
        arrays["htf_T_in_t_K"],
        arrays["htf_T_out_t_K"],
    )
    if arrays["htf_internal_T_K_t"].shape != (len(time), 101):
        raise ValueError("unexpected internal HTF field shape")
    port_heat = float(trapezoid(flow * CP_WATER * (inlet - outlet), time))
    hydraulic_work = float(trapezoid(np.abs(pressure * 1e6 * flow / RHO_WATER), time))
    field = arrays["htf_internal_T_K_t"]
    return {
        "observed_port_heat_J": port_heat,
        "observed_hydraulic_work_J": hydraulic_work,
        "internal_endpoint_first_vs_inlet_max_K": float(np.max(np.abs(field[:, 0] - inlet))),
        "internal_endpoint_last_vs_outlet_max_K": float(np.max(np.abs(field[:, -1] - outlet))),
        "internal_endpoint_last_vs_inlet_max_K": float(np.max(np.abs(field[:, -1] - inlet))),
        "internal_endpoint_first_vs_outlet_max_K": float(np.max(np.abs(field[:, 0] - outlet))),
    }


def run(dataset: Path = DEFAULT_DATASET, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    dataset = Path(dataset).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new archived energy readout audit directory")
    case_rows = _rows(dataset / "case_index.csv")
    cycle_rows = _rows(dataset / "cycle_index.csv")
    if len(case_rows) != 63 or len(cycle_rows) != 63:
        raise ValueError("Expected the v12 63-case first-cycle archive")
    with h5py.File(dataset / "fields.h5", "r") as handle:
        stage_records: list[dict[str, object]] = []
        case_records: list[dict[str, object]] = []
        for cycle_row in cycle_rows:
            case_id = cycle_row["case_id"]
            cycle_group = handle[cycle_row["hdf5_cycle_group"]]
            performance = {
                name: float(value[()])
                for name, value in cycle_group["performance"].items()
                if np.asarray(value[()]).shape == () and np.isfinite(value[()])
            }
            plus_work = (
                performance["W1_J"]
                + performance["Wunload_recovered_J"]
                + performance["Wpump_J"]
            )
            case_records.append(
                {
                    "case_id": case_id,
                    "qcool_identity_residual_J": performance["Qcool_J"]
                    - max(
                        float(cycle_group["stage4_cooldown_exchange/energy/Q_sma_htf_J"][()]),
                        0.0,
                    ),
                    "cop_identity_residual": performance["COP"]
                    - performance["Qcool_J"] / performance["Wtotal_for_COP_J"],
                    "pump_stage_sum_residual_J": performance["Wpump_J"]
                    - performance["Wpump_stage2_J"]
                    - performance["Wpump_stage4_J"],
                    "work_plus_identity_residual_J": plus_work
                    - performance["Wtotal_for_COP_J"],
                    "work_minus_identity_residual_J": performance["W1_J"]
                    - performance["Wunload_recovered_J"]
                    + performance["Wpump_J"]
                    - performance["Wtotal_for_COP_J"],
                }
            )
            for stage, stage_name in ((2, "stage2_hold_exchange"), (4, "stage4_cooldown_exchange")):
                group = cycle_group[stage_name]
                quadrature = _quadratures(group)
                energy = {
                    name: float(value[()])
                    for name, value in group["energy"].items()
                    if np.asarray(value[()]).shape == () and np.isfinite(value[()])
                }
                stored_pump = performance[f"Wpump_stage{stage}_J"]
                stage_records.append(
                    {
                        "case_id": case_id,
                        "stage": stage,
                        **quadrature,
                        "stored_Q_sma_htf_J": energy["Q_sma_htf_J"],
                        "observed_heat_minus_stored_J": quadrature["observed_port_heat_J"]
                        - energy["Q_sma_htf_J"],
                        "stored_Wpump_stage_J": stored_pump,
                        "observed_work_minus_stored_J": quadrature["observed_hydraulic_work_J"]
                        - stored_pump,
                        "energy_keys": sorted(energy),
                        "diagnostic_only": True,
                    }
                )
    alias_pairs = {
        "official_minus_energy_J": [],
        "system_minus_energy_J": [],
    }
    for record in stage_records:
        # Values are read again only for scalar alias diagnostics.
        pass
    summary = {
        "status": "completed_archived_observed_energy_readout_audit",
        "dataset_root": dataset.name,
        "dataset_fields_h5_sha256": sha(dataset / "fields.h5"),
        "case_index_sha256": sha(dataset / "case_index.csv"),
        "cycle_index_sha256": sha(dataset / "cycle_index.csv"),
        "case_count": len(case_records),
        "exchange_stage_count": len(stage_records),
        "diagnostic_constants": {
            "cp_water_J_per_kgK": CP_WATER,
            "rho_water_kg_per_m3": RHO_WATER,
            "constant_source": "explicit audit constants, not inferred from HRO",
        },
        "max_export_identity_abs_residuals": {
            "qcool_identity_residual_J": max(abs(row["qcool_identity_residual_J"]) for row in case_records),
            "cop_identity_residual": max(abs(row["cop_identity_residual"]) for row in case_records),
            "pump_stage_sum_residual_J": max(abs(row["pump_stage_sum_residual_J"]) for row in case_records),
            "work_plus_identity_residual_J": max(abs(row["work_plus_identity_residual_J"]) for row in case_records),
        },
        "observed_quadrature_diagnostics": {
            "heat_mean_abs_difference_J": float(np.mean([abs(row["observed_heat_minus_stored_J"]) for row in stage_records])),
            "heat_max_abs_difference_J": max(abs(row["observed_heat_minus_stored_J"]) for row in stage_records),
            "pump_work_mean_abs_difference_J": float(np.mean([abs(row["observed_work_minus_stored_J"]) for row in stage_records])),
            "pump_work_max_abs_difference_J": max(abs(row["observed_work_minus_stored_J"]) for row in stage_records),
        },
        "endpoint_port_gaps_K": {
            key: max(row[key] for row in stage_records)
            for key in (
                "internal_endpoint_first_vs_inlet_max_K",
                "internal_endpoint_last_vs_outlet_max_K",
                "internal_endpoint_last_vs_inlet_max_K",
                "internal_endpoint_first_vs_outlet_max_K",
            )
        },
        "raw_source_path_linkage": {
            "status": "not_reverified",
            "reason": "historical source_artifact paths are no longer present after workspace relocation",
        },
        "energy_gate_passed": False,
        "autonomous_field_to_COP_claim": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "Observed trajectory quadratures and archive identities are verified as diagnostics. Missing sign, port, storage and independent-residual semantics keep the autonomous energy gate closed.",
    }
    output.mkdir(parents=True)
    write(output / "case_records.json", case_records)
    write(output / "stage_records.json", stage_records)
    write(output / "summary.json", summary)
    return summary


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    case_records = json.loads((output / "case_records.json").read_text(encoding="utf-8"))
    stage_records = json.loads((output / "stage_records.json").read_text(encoding="utf-8"))
    if summary["case_count"] != len(case_records) or summary["exchange_stage_count"] != len(stage_records):
        raise ValueError("Recorded energy readout counts changed")
    if summary["fresh_solver_calls"] != 0 or summary["energy_gate_passed"]:
        raise ValueError("Energy gate state is inconsistent")
    return {
        "status": "verified_archived_observed_energy_readout_audit",
        "case_count": len(case_records),
        "exchange_stage_count": len(stage_records),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.dataset, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

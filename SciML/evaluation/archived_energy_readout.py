"""Read archived energy channels without turning them into model inputs.

The adapter makes the distinction between an observed solver readout and an
autonomous prediction explicit.  It returns measured trajectories and stored
terms for audit work, while refusing an energy claim until the semantic
contract is supplied by the dataset manifest.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import trapezoid

from .energy_contract_manifest import EnergyContractManifest


class EnergyContractIncomplete(RuntimeError):
    """Raised when a caller asks for an autonomous energy claim too early."""


def _series(time: np.ndarray, *values: np.ndarray) -> tuple[np.ndarray, ...]:
    time = np.asarray(time, dtype=np.float64)
    arrays = tuple(np.asarray(value, dtype=np.float64) for value in values)
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        raise ValueError("time must be finite and strictly increasing")
    if any(value.shape != time.shape or not np.isfinite(value).all() for value in arrays):
        raise ValueError("aligned observations must be finite one-dimensional arrays")
    return (time, *arrays)


@dataclass(frozen=True)
class ArchivedStageReadout:
    """One observed exchange-stage record from the archived HDF5 corpus."""

    case_id: str
    cycle: int
    stage: int
    time_local_s: np.ndarray
    mass_flow_t_kgps: np.ndarray
    pressure_pi_command_MPa_t: np.ndarray
    htf_T_in_t_K: np.ndarray
    htf_T_out_t_K: np.ndarray
    htf_internal_T_K_t: np.ndarray
    energy: dict[str, float]
    performance: dict[str, float]

    def validate(self) -> None:
        if self.stage not in (2, 4) or self.cycle < 1:
            raise ValueError("archived readout must identify exchange stage 2 or 4 and a positive cycle")
        time, flow, pressure, inlet, outlet = _series(
            self.time_local_s,
            self.mass_flow_t_kgps,
            self.pressure_pi_command_MPa_t,
            self.htf_T_in_t_K,
            self.htf_T_out_t_K,
        )
        if self.htf_internal_T_K_t.shape != (len(time), 101) or not np.isfinite(self.htf_internal_T_K_t).all():
            raise ValueError("internal HTF field must have shape [time, 101] and be finite")
        if not self.energy or not all(np.isfinite(value) for value in self.energy.values()):
            raise ValueError("stored energy terms must be finite")
        if not self.performance or not all(np.isfinite(value) for value in self.performance.values()):
            raise ValueError("stored performance terms must be finite")

    def diagnostic_terms(self, *, cp_water_J_per_kgK: float, rho_water_kg_per_m3: float) -> dict[str, float | bool]:
        """Compute observed-port diagnostics under the archive hydraulic convention.

        These values use realized trajectories and are therefore audit readouts.
        They are not predictions from the HRO state and field inputs.
        """

        self.validate()
        if cp_water_J_per_kgK <= 0 or rho_water_kg_per_m3 <= 0:
            raise ValueError("water properties must be positive")
        time, flow, pressure, inlet, outlet = _series(
            self.time_local_s,
            self.mass_flow_t_kgps,
            self.pressure_pi_command_MPa_t,
            self.htf_T_in_t_K,
            self.htf_T_out_t_K,
        )
        port_heat = float(trapezoid(flow * cp_water_J_per_kgK * (inlet - outlet), time))
        hydraulic_work = float(trapezoid(np.abs(pressure * 1e6 * flow / rho_water_kg_per_m3), time))
        return {
            "observed_port_heat_J": port_heat,
            "observed_hydraulic_work_J": hydraulic_work,
            "stored_stage_heat_J": float(self.energy.get("Q_sma_htf_J", np.nan)),
            "stored_stage_pump_work_J": float(self.performance.get(f"Wpump_stage{self.stage}_J", np.nan)),
            "diagnostic_only": True,
        }

    def require_autonomous_energy_contract(self, manifest: EnergyContractManifest | None = None) -> None:
        """Refuse an autonomous claim until the semantic manifest is complete."""

        if manifest is None or not manifest.complete:
            if manifest is None:
                missing = "manifest unavailable"
            else:
                blocking = list(dict.fromkeys(manifest.missing_fields() + list(manifest.schema_issues)))
                missing = ", ".join(blocking) or "schema issues"
            raise EnergyContractIncomplete(
                "Archived readout requires a complete semantic energy manifest before an autonomous claim. "
                f"Missing: {missing}"
            )


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_archived_stage(dataset_root: Path, case_id: str, stage: int, cycle: int = 1) -> ArchivedStageReadout:
    """Load one observed stage from a v11-compatible archived dataset."""

    if stage not in (2, 4) or cycle < 1:
        raise ValueError("stage must be 2 or 4 and cycle must be positive")
    rows = [
        row
        for row in _read_rows(dataset_root / "cycle_index.csv")
        if row["case_id"] == case_id and int(row["cycle_index"]) == cycle
    ]
    if len(rows) != 1:
        raise ValueError(f"expected one cycle row for {case_id!r}, cycle {cycle}")
    row = rows[0]
    stage_name = {2: "stage2_hold_exchange", 4: "stage4_cooldown_exchange"}[stage]
    with h5py.File(dataset_root / "fields.h5", "r") as handle:
        group = handle[row["hdf5_cycle_group"]][stage_name]
        arrays = {
            name: np.asarray(group[name][()], dtype=np.float64).copy()
            for name in (
                "time_local_s",
                "mass_flow_t_kgps",
                "pressure_pi_command_MPa_t",
                "htf_T_in_t_K",
                "htf_T_out_t_K",
                "htf_internal_T_K_t",
            )
        }
        energy = {
            name: float(group["energy"][name][()])
            for name in group["energy"].keys()
            if np.asarray(group["energy"][name][()]).shape == ()
            and np.isfinite(group["energy"][name][()])
        }
        performance_group = handle[row["hdf5_cycle_group"]]["performance"]
        performance = {
            name: float(performance_group[name][()])
            for name in performance_group.keys()
            if np.asarray(performance_group[name][()]).shape == ()
            and np.isfinite(performance_group[name][()])
        }
    result = ArchivedStageReadout(
        case_id=case_id,
        cycle=cycle,
        stage=stage,
        energy=energy,
        performance=performance,
        **arrays,
    )
    result.validate()
    return result

"""Explicit semantic manifest required for autonomous energy readout."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_TEXT_FIELDS = (
    "flow_sign_convention",
    "pressure_command_convention",
    "restart_storage_ownership",
    "environment_heat_method",
    "internal_pipe_fluid_method",
    "independent_residual_source",
    "independent_residual_formula",
)
REQUIRED_PORT_FIELDS = (
    "stage2_hold_exchange.inlet",
    "stage2_hold_exchange.outlet",
    "stage4_cooldown_exchange.inlet",
    "stage4_cooldown_exchange.outlet",
)


@dataclass(frozen=True)
class EnergyContractManifest:
    """Semantic ownership and sign declarations for energy readout fields."""

    version: str
    flow_sign_convention: str
    pressure_command_convention: str
    restart_storage_ownership: str
    environment_heat_method: str
    internal_pipe_fluid_method: str
    independent_residual_source: str
    independent_residual_formula: str
    port_owners: dict[str, dict[str, str]]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EnergyContractManifest":
        ports = value.get("port_owners")
        if not isinstance(ports, dict):
            raise ValueError("port_owners must be an object")
        return cls(
            version=str(value.get("version", "")),
            flow_sign_convention=str(value.get("flow_sign_convention", "")),
            pressure_command_convention=str(value.get("pressure_command_convention", "")),
            restart_storage_ownership=str(value.get("restart_storage_ownership", "")),
            environment_heat_method=str(value.get("environment_heat_method", "")),
            internal_pipe_fluid_method=str(value.get("internal_pipe_fluid_method", "")),
            independent_residual_source=str(value.get("independent_residual_source", "")),
            independent_residual_formula=str(value.get("independent_residual_formula", "")),
            port_owners={
                str(stage): {str(name): str(owner) for name, owner in stage_values.items()}
                for stage, stage_values in ports.items()
                if isinstance(stage_values, dict)
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> "EnergyContractManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def missing_fields(self) -> list[str]:
        missing = [name for name in REQUIRED_TEXT_FIELDS if not getattr(self, name).strip()]
        for path in REQUIRED_PORT_FIELDS:
            stage, name = path.split(".", 1)
            if not self.port_owners.get(stage, {}).get(name, "").strip():
                missing.append(f"port_owners.{path}")
        if not self.version.strip():
            missing.append("version")
        return missing

    @property
    def complete(self) -> bool:
        return not self.missing_fields()

    def status(self) -> dict[str, object]:
        missing = self.missing_fields()
        return {
            "manifest_complete": not missing,
            "missing_fields": missing,
            "autonomous_energy_claim_allowed": not missing,
        }

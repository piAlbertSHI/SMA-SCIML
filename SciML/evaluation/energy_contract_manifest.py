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
    schema_issues: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EnergyContractManifest":
        if not isinstance(value, dict):
            raise ValueError("energy contract manifest must be an object")
        ports = value.get("port_owners")
        if not isinstance(ports, dict):
            raise ValueError("port_owners must be an object")

        schema_issues: list[str] = []

        def declared_text(name: str) -> str:
            raw = value.get(name, "")
            if isinstance(raw, str):
                return raw
            schema_issues.append(name)
            return ""

        port_owners: dict[str, dict[str, str]] = {}
        for stage, stage_values in ports.items():
            stage_name = str(stage)
            if not isinstance(stage_values, dict):
                schema_issues.append(f"port_owners.{stage_name}")
                continue
            port_owners[stage_name] = {}
            for name, owner in stage_values.items():
                owner_name = str(name)
                if isinstance(owner, str):
                    port_owners[stage_name][owner_name] = owner
                else:
                    schema_issues.append(f"port_owners.{stage_name}.{owner_name}")
                    port_owners[stage_name][owner_name] = ""

        return cls(
            version=declared_text("version"),
            flow_sign_convention=declared_text("flow_sign_convention"),
            pressure_command_convention=declared_text("pressure_command_convention"),
            restart_storage_ownership=declared_text("restart_storage_ownership"),
            environment_heat_method=declared_text("environment_heat_method"),
            internal_pipe_fluid_method=declared_text("internal_pipe_fluid_method"),
            independent_residual_source=declared_text("independent_residual_source"),
            independent_residual_formula=declared_text("independent_residual_formula"),
            port_owners=port_owners,
            schema_issues=tuple(schema_issues),
        )

    @classmethod
    def load(cls, path: str | Path) -> "EnergyContractManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def missing_fields(self) -> list[str]:
        def nonempty_text(value: object) -> bool:
            return isinstance(value, str) and bool(value.strip())

        missing = [name for name in REQUIRED_TEXT_FIELDS if not nonempty_text(getattr(self, name))]
        for path in REQUIRED_PORT_FIELDS:
            stage, name = path.split(".", 1)
            if not nonempty_text(self.port_owners.get(stage, {}).get(name, "")):
                missing.append(f"port_owners.{path}")
        if not nonempty_text(self.version):
            missing.append("version")
        return missing

    @property
    def complete(self) -> bool:
        return not self.missing_fields() and not self.schema_issues

    def status(self) -> dict[str, object]:
        missing = self.missing_fields()
        issues = list(self.schema_issues)
        return {
            "manifest_complete": not missing and not issues,
            "missing_fields": missing,
            "schema_issues": issues,
            "autonomous_energy_claim_allowed": not missing and not issues,
        }

"""Explicit restart and hidden-state ownership manifest for WP3."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_TEXT_FIELDS = (
    "restart_state_owner",
    "hidden_storage_owner",
    "inactive_placeholder_policy",
    "restart_observation_authority",
)
REQUIRED_TRANSITIONS = ("stage4_to_next_cycle_stage1", "stage2_to_stage3", "stage4_to_stage5")


@dataclass(frozen=True)
class RestartContractManifest:
    version: str
    restart_state_owner: str
    hidden_storage_owner: str
    inactive_placeholder_policy: str
    restart_observation_authority: str
    transition_owners: dict[str, str]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RestartContractManifest":
        transitions = value.get("transition_owners")
        if not isinstance(transitions, dict):
            raise ValueError("transition_owners must be an object")
        return cls(
            version=str(value.get("version", "")),
            restart_state_owner=str(value.get("restart_state_owner", "")),
            hidden_storage_owner=str(value.get("hidden_storage_owner", "")),
            inactive_placeholder_policy=str(value.get("inactive_placeholder_policy", "")),
            restart_observation_authority=str(value.get("restart_observation_authority", "")),
            transition_owners={str(key): str(val) for key, val in transitions.items()},
        )

    @classmethod
    def load(cls, path: str | Path) -> "RestartContractManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def missing_fields(self) -> list[str]:
        missing = [name for name in REQUIRED_TEXT_FIELDS if not getattr(self, name).strip()]
        if not self.version.strip():
            missing.append("version")
        missing.extend(
            f"transition_owners.{name}"
            for name in REQUIRED_TRANSITIONS
            if not self.transition_owners.get(name, "").strip()
        )
        return missing

    @property
    def complete(self) -> bool:
        return not self.missing_fields()

    def status(self) -> dict[str, object]:
        missing = self.missing_fields()
        return {"manifest_complete": not missing, "missing_fields": missing, "autonomous_restart_claim_allowed": not missing}

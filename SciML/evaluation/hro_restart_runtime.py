"""Portable runtime restart payloads for the HRO state operator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


SCHEMA = "hro_restart_runtime_v1"
STATE_WIDTH = 515
HIDDEN_WIDTH = 256


@dataclass(frozen=True)
class HRORestartPayload:
    """Explicit state and learned hidden state needed for exact continuation."""

    state: np.ndarray
    hidden: np.ndarray
    cycle: int
    next_stage: int
    schema: str = SCHEMA

    @classmethod
    def from_tensors(
        cls,
        state: torch.Tensor,
        hidden: torch.Tensor,
        *,
        cycle: int,
        next_stage: int,
    ) -> "HRORestartPayload":
        if not isinstance(state, torch.Tensor) or not isinstance(hidden, torch.Tensor):
            raise TypeError("state and hidden must be torch tensors")
        payload = cls(
            state=state.detach().to("cpu").contiguous().numpy().copy(),
            hidden=hidden.detach().to("cpu").contiguous().numpy().copy(),
            cycle=int(cycle),
            next_stage=int(next_stage),
        )
        payload.validate()
        return payload

    @classmethod
    def load(cls, path: str | Path) -> "HRORestartPayload":
        with np.load(path, allow_pickle=False) as archive:
            schema = str(np.asarray(archive["schema"]).item())
            payload = cls(
                state=np.asarray(archive["state"]).copy(),
                hidden=np.asarray(archive["hidden"]).copy(),
                cycle=int(np.asarray(archive["cycle"]).item()),
                next_stage=int(np.asarray(archive["next_stage"]).item()),
                schema=schema,
            )
        payload.validate()
        return payload

    def validate(self, *, batch_size: int | None = None) -> None:
        if self.schema != SCHEMA:
            raise ValueError(f"unsupported restart schema: {self.schema!r}")
        if self.state.ndim != 2 or self.state.shape[1] != STATE_WIDTH:
            raise ValueError(f"state must have shape (batch, {STATE_WIDTH})")
        if self.hidden.ndim != 2 or self.hidden.shape[1] != HIDDEN_WIDTH:
            raise ValueError(f"hidden must have shape (batch, {HIDDEN_WIDTH})")
        if self.hidden.shape[0] != self.state.shape[0]:
            raise ValueError("state and hidden batch sizes must match")
        if batch_size is not None and self.state.shape[0] != batch_size:
            raise ValueError("restart batch size mismatch")
        if self.cycle < 1 or self.next_stage not in range(1, 6):
            raise ValueError("cycle and next_stage are outside the supported HRO schedule")
        if not np.isfinite(self.state).all() or not np.isfinite(self.hidden).all():
            raise ValueError("restart payload contains nonfinite values")

    def save(self, path: str | Path) -> None:
        self.validate()
        np.savez_compressed(
            path,
            schema=np.asarray(self.schema),
            state=self.state,
            hidden=self.hidden,
            cycle=np.asarray(self.cycle, dtype=np.int64),
            next_stage=np.asarray(self.next_stage, dtype=np.int64),
        )

    def to_tensors(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.validate()
        state = torch.from_numpy(self.state.copy())
        hidden = torch.from_numpy(self.hidden.copy())
        if dtype is not None:
            state = state.to(dtype=dtype)
            hidden = hidden.to(dtype=dtype)
        if device is not None:
            state = state.to(device)
            hidden = hidden.to(device)
        return state, hidden

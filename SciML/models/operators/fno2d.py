"""Regular-grid two-dimensional space-time Fourier neural operator prototype.

The module predicts a two-channel exchange field on a regular local-time by
space grid.  The supplied stage-entry field is preserved exactly at local time
zero.  This branch is intentionally separate from the validated HRO path and
does not claim material or grid-transfer accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


def _complex_weight(width: int, modes_time: int, modes_space: int) -> torch.Tensor:
    scale = 1.0 / max(1, width * width)
    return scale * torch.randn(width, width, modes_time, modes_space, dtype=torch.cdouble)


class SpectralConv2d(nn.Module):
    """Low-frequency 2-D Fourier mixing with a local residual branch."""

    def __init__(self, width: int, modes_time: int, modes_space: int) -> None:
        super().__init__()
        if width < 1 or modes_time < 1 or modes_space < 1:
            raise ValueError("width and Fourier mode counts must be positive")
        self.width = int(width)
        self.modes_time = int(modes_time)
        self.modes_space = int(modes_space)
        self.weight_positive = nn.Parameter(_complex_weight(width, modes_time, modes_space))
        self.weight_negative = nn.Parameter(_complex_weight(width, modes_time, modes_space))
        self.local = nn.Conv2d(width, width, kernel_size=1)

    @staticmethod
    def _multiply(input_ft: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", input_ft, weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 4 or values.shape[1] != self.width:
            raise ValueError("SpectralConv2d expects [batch, width, time, space]")
        batch, _, time_size, space_size = values.shape
        frequency = torch.fft.rfft2(values, dim=(-2, -1), norm="ortho")
        output = torch.zeros(
            batch,
            self.width,
            time_size,
            space_size // 2 + 1,
            dtype=frequency.dtype,
            device=values.device,
        )
        time_modes = min(self.modes_time, time_size // 2)
        space_modes = min(self.modes_space, space_size // 2 + 1)
        if time_modes:
            output[:, :, :time_modes, :space_modes] = self._multiply(
                frequency[:, :, :time_modes, :space_modes],
                self.weight_positive[:, :, :time_modes, :space_modes].to(frequency),
            )
            output[:, :, -time_modes:, :space_modes] = self._multiply(
                frequency[:, :, -time_modes:, :space_modes],
                self.weight_negative[:, :, :time_modes, :space_modes].to(frequency),
            )
        spectral = torch.fft.irfft2(output, s=(time_size, space_size), dim=(-2, -1), norm="ortho")
        return spectral + self.local(values)


@dataclass(frozen=True)
class FNO2DConfig:
    """Configuration for the regular-grid space-time operator."""

    width: int = 24
    modes_time: int = 8
    modes_space: int = 12
    layers: int = 3
    condition_dim: int = 9
    output_channels: int = 2

    def __post_init__(self) -> None:
        if min(self.width, self.modes_time, self.modes_space, self.layers, self.output_channels) < 1:
            raise ValueError("FNO2D dimensions must be positive")
        if self.condition_dim < 0:
            raise ValueError("condition_dim must be nonnegative")


class SpaceTimeFNO2d(nn.Module):
    """Conditioned space-time FNO with an exact stage-entry field."""

    def __init__(self, config: FNO2DConfig | None = None) -> None:
        super().__init__()
        self.config = config or FNO2DConfig()
        c = self.config
        self.lift = nn.Conv2d(c.output_channels + 2, c.width, kernel_size=1)
        self.condition = nn.Linear(c.condition_dim, c.width) if c.condition_dim else None
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(c.width, c.modes_time, c.modes_space) for _ in range(c.layers)]
        )
        self.norms = nn.ModuleList([nn.GroupNorm(4, c.width) for _ in range(c.layers)])
        self.projection = nn.Sequential(
            nn.Conv2d(c.width, c.width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c.width, c.output_channels, kernel_size=1),
        )
        self.double()

    @staticmethod
    def _validate_grid(times: torch.Tensor, positions: torch.Tensor) -> None:
        if times.ndim != 1 or positions.ndim != 1 or len(times) < 2 or len(positions) < 2:
            raise ValueError("times and positions must be nonempty one-dimensional grids")
        if not torch.isfinite(times).all() or not torch.isfinite(positions).all():
            raise ValueError("times and positions must be finite")
        if torch.any(times < 0) or torch.any(times > 1) or torch.any(positions < 0) or torch.any(positions > 1):
            raise ValueError("times and positions must lie in [0, 1]")
        if not torch.all(torch.diff(times) > 0) or not torch.all(torch.diff(positions) > 0):
            raise ValueError("times and positions must increase")
        if not torch.allclose(torch.diff(times), torch.diff(times)[0], rtol=1e-6, atol=1e-8):
            raise ValueError("FNO2D requires a uniform time grid")
        if not torch.allclose(torch.diff(positions), torch.diff(positions)[0], rtol=1e-6, atol=1e-8):
            raise ValueError("FNO2D requires a uniform spatial grid")

    def forward(
        self,
        initial_field: torch.Tensor,
        condition: torch.Tensor | None = None,
        *,
        times: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        if initial_field.ndim != 3 or initial_field.shape[1] != c.output_channels:
            raise ValueError("initial_field must have shape [batch, output_channels, space]")
        if not torch.isfinite(initial_field).all():
            raise ValueError("initial_field contains non-finite values")
        batch, _, space_size = initial_field.shape
        times = torch.linspace(0, 1, 50, dtype=initial_field.dtype, device=initial_field.device) if times is None else times
        positions = torch.linspace(0, 1, space_size, dtype=initial_field.dtype, device=initial_field.device) if positions is None else positions
        self._validate_grid(times, positions)
        if len(positions) != space_size:
            raise ValueError("positions must match the initial-field spatial size")
        if condition is None:
            if c.condition_dim:
                raise ValueError("condition is required for the configured condition_dim")
        elif condition.shape != (batch, c.condition_dim) or not torch.isfinite(condition).all():
            raise ValueError("condition has an invalid shape or contains non-finite values")

        time_grid = times.view(1, 1, -1, 1).expand(batch, 1, len(times), space_size)
        space_grid = positions.view(1, 1, 1, -1).expand(batch, 1, len(times), space_size)
        entry = initial_field[:, :, None, :].expand(batch, c.output_channels, len(times), space_size)
        hidden = self.lift(torch.cat((entry, time_grid, space_grid), dim=1))
        if self.condition is not None:
            hidden = hidden + self.condition(condition).to(hidden)[:, :, None, None]
        for layer, norm in zip(self.spectral_layers, self.norms):
            hidden = norm(torch.nn.functional.gelu(layer(hidden)))
        residual = self.projection(hidden)
        gate = -torch.expm1(-4.0 * times).view(1, 1, -1, 1)
        return entry + gate * residual

    def parameter_report(self) -> dict[str, int]:
        return {"trainable": sum(parameter.numel() for parameter in self.parameters())}

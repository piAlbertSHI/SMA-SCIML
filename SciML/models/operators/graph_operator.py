"""Path-graph space-time neural operator prototype for WP4 research."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GraphOperatorConfig:
    width: int = 32
    layers: int = 3
    condition_dim: int = 9
    output_channels: int = 2

    def __post_init__(self) -> None:
        if min(self.width, self.layers, self.output_channels) < 1:
            raise ValueError("graph-operator dimensions must be positive")
        if self.condition_dim < 0:
            raise ValueError("condition_dim must be nonnegative")


def _path_edges(node_count: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if node_count < 2:
        raise ValueError("a path graph needs at least two spatial nodes")
    nodes = torch.arange(node_count - 1, device=device)
    source = torch.cat((nodes, nodes + 1))
    target = torch.cat((nodes + 1, nodes))
    degree = torch.zeros(node_count, dtype=torch.float64, device=device)
    degree.index_add_(0, target, torch.ones_like(target, dtype=torch.float64))
    return torch.stack((source, target)), degree


class GraphMessageLayer(nn.Module):
    """Degree-normalized message passing on a one-dimensional spatial graph."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.self_projection = nn.Linear(width, width)
        self.neighbor_projection = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, values: torch.Tensor, edge_index: torch.Tensor, degree: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3:
            raise ValueError("GraphMessageLayer expects [batch*time, nodes, width]")
        source, target = edge_index
        messages = torch.zeros_like(values)
        messages.index_add_(1, target, values[:, source])
        messages = messages / degree.clamp_min(1).to(values).view(1, -1, 1)
        return self.norm(F.gelu(self.self_projection(values) + self.neighbor_projection(messages)))


class PathGraphSpaceTimeOperator(nn.Module):
    """Conditioned path-graph operator with an exact time-zero entry field."""

    def __init__(self, config: GraphOperatorConfig | None = None) -> None:
        super().__init__()
        self.config = config or GraphOperatorConfig()
        c = self.config
        self.lift = nn.Linear(c.output_channels + 2, c.width)
        self.condition = nn.Linear(c.condition_dim, c.width) if c.condition_dim else None
        self.layers = nn.ModuleList([GraphMessageLayer(c.width) for _ in range(c.layers)])
        self.projection = nn.Sequential(nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, c.output_channels))
        self.double()

    @staticmethod
    def _validate_grid(times: torch.Tensor, positions: torch.Tensor) -> None:
        if times.ndim != 1 or positions.ndim != 1 or len(times) < 2 or len(positions) < 2:
            raise ValueError("times and positions must be one-dimensional grids")
        if not torch.isfinite(times).all() or not torch.isfinite(positions).all():
            raise ValueError("times and positions must be finite")
        if torch.any(times < 0) or torch.any(times > 1) or torch.any(positions < 0) or torch.any(positions > 1):
            raise ValueError("times and positions must lie in [0, 1]")
        if not torch.all(torch.diff(times) > 0) or not torch.all(torch.diff(positions) > 0):
            raise ValueError("times and positions must increase")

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
            raise ValueError("initial_field must have shape [batch, output_channels, nodes]")
        if not torch.isfinite(initial_field).all():
            raise ValueError("initial_field contains non-finite values")
        batch, _, node_count = initial_field.shape
        times = torch.linspace(0, 1, 50, dtype=initial_field.dtype, device=initial_field.device) if times is None else times
        positions = torch.linspace(0, 1, node_count, dtype=initial_field.dtype, device=initial_field.device) if positions is None else positions
        self._validate_grid(times, positions)
        if len(positions) != node_count:
            raise ValueError("positions must match initial_field node count")
        if condition is None:
            if c.condition_dim:
                raise ValueError("condition is required for the configured condition_dim")
        elif condition.shape != (batch, c.condition_dim) or not torch.isfinite(condition).all():
            raise ValueError("condition has an invalid shape or contains non-finite values")

        time_grid = times.view(1, -1, 1, 1).expand(batch, len(times), node_count, 1)
        space_grid = positions.view(1, 1, -1, 1).expand(batch, len(times), node_count, 1)
        entry = initial_field.transpose(1, 2).unsqueeze(1).expand(batch, len(times), node_count, c.output_channels)
        values = self.lift(torch.cat((entry, time_grid, space_grid), dim=-1))
        if self.condition is not None:
            values = values + self.condition(condition).to(values)[:, None, None, :]
        edge_index, degree = _path_edges(node_count, values.device)
        values = values.reshape(batch * len(times), node_count, c.width)
        for layer in self.layers:
            values = layer(values, edge_index, degree)
        correction = self.projection(values).reshape(batch, len(times), node_count, c.output_channels)
        gate = -torch.expm1(-4.0 * times).view(1, -1, 1, 1)
        return (entry + gate * correction).permute(0, 3, 1, 2)

    def parameter_report(self) -> dict[str, int]:
        return {"trainable": sum(parameter.numel() for parameter in self.parameters())}

"""Compact shared-interface baselines for the HRO general-operator study.

These baselines intentionally consume the same input samples, controls, events,
and query points as HRO-General. FNO operates on regular grids; its benchmark
adapter is responsible for the frozen point-to-grid interpolation rule.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn

from .fno2d import SpectralConv2d
from .hro_general import FourierFeatures, GraphResidualLayer


@dataclass(frozen=True)
class PointOperatorConfig:
    spatial_dim: int
    input_channels: int
    output_channels: int
    parameter_dim: int = 0
    control_dim: int = 0
    boundary_dim: int = 0
    width: int = 64
    rank: int = 48
    fourier_bands: int = 6
    graph_layers: int = 3
    nearest_nodes: int = 12

    def __post_init__(self) -> None:
        if min(self.spatial_dim, self.input_channels, self.output_channels,
               self.width, self.rank, self.nearest_nodes) < 1:
            raise ValueError("spatial, channel, width, rank, and neighbor sizes must be positive")
        if min(self.parameter_dim, self.control_dim, self.boundary_dim,
               self.fourier_bands, self.graph_layers) < 0:
            raise ValueError("optional dimensions and layer counts must be nonnegative")


def _expanded_points(values: torch.Tensor, batch: int, label: str) -> torch.Tensor:
    if values.ndim == 2:
        values = values.unsqueeze(0)
    if values.ndim != 3 or values.shape[0] not in (1, batch):
        raise ValueError(f"{label} must be [points, channels] or [batch, points, channels]")
    return values.expand(batch, -1, -1) if values.shape[0] == 1 and batch > 1 else values


def _normalize_query_times(
    query_times: torch.Tensor,
    batch: int,
    reference: torch.Tensor,
) -> torch.Tensor:
    if query_times.ndim == 1:
        query_times = query_times.unsqueeze(0).expand(batch, -1)
    if query_times.ndim != 2 or query_times.shape[0] != batch or query_times.shape[1] < 1:
        raise ValueError("query_times must be [times] or [batch, times]")
    query_times = query_times.to(reference)
    if not torch.isfinite(query_times).all() or torch.any(query_times < 0):
        raise ValueError("query_times must be finite and nonnegative")
    if query_times.shape[1] > 1 and torch.any(torch.diff(query_times, dim=1) <= 0):
        raise ValueError("query_times must increase strictly")
    return query_times


def _check_condition(
    batch: int,
    times: torch.Tensor,
    controls: torch.Tensor | None,
    events: torch.Tensor | None,
    parameters: torch.Tensor | None,
    config: PointOperatorConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = times.shape[1]
    if config.control_dim:
        if controls is None or controls.shape != (batch, count, config.control_dim):
            raise ValueError("controls must match [batch, query_times, control_dim]")
        if not torch.isfinite(controls).all():
            raise ValueError("controls contain non-finite values")
    elif controls is None:
        controls = times.new_zeros((batch, count, 0))
    elif controls.shape != (batch, count, 0):
        raise ValueError("controls supplied to a model with control_dim=0")
    controls = controls.to(times)

    if events is None:
        events = torch.full((batch, count), -1, dtype=torch.long, device=times.device)
    elif events.shape != (batch, count) or events.dtype not in (
        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
    ):
        raise ValueError("events must be integer IDs with shape [batch, query_times]")
    else:
        events = events.to(device=times.device, dtype=torch.long)
    if torch.any(events < -1):
        raise ValueError("event IDs must be -1 or nonnegative")

    if config.parameter_dim:
        if parameters is None or parameters.shape != (batch, config.parameter_dim):
            raise ValueError("parameters must match [batch, parameter_dim]")
        if not torch.isfinite(parameters).all():
            raise ValueError("parameters contain non-finite values")
    elif parameters is None:
        parameters = times.new_zeros((batch, 0))
    elif parameters.shape != (batch, 0):
        raise ValueError("parameters supplied to a model with parameter_dim=0")
    parameters = parameters.to(times)
    return controls, events, parameters


class PointDeepONet(nn.Module):
    """Permutation-invariant branch encoder and coordinate/time trunk."""

    def __init__(self, config: PointOperatorConfig) -> None:
        super().__init__()
        c = config
        self.config = c
        self.coordinates = FourierFeatures(c.spatial_dim, c.fourier_bands)
        self.query_time = FourierFeatures(1, c.fourier_bands)
        branch_dim = self.coordinates.output_dim + c.input_channels + c.boundary_dim
        trunk_dim = self.coordinates.output_dim + self.query_time.output_dim + c.boundary_dim
        event_dim = 17  # -1 plus up to sixteen event IDs; checked at call time
        condition_dim = c.control_dim + c.parameter_dim + event_dim
        self.branch = nn.Sequential(
            nn.Linear(branch_dim, c.width), nn.GELU(),
            nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, c.width),
        )
        self.trunk = nn.Sequential(
            nn.Linear(trunk_dim + condition_dim, c.width), nn.GELU(),
            nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, c.rank),
        )
        self.branch_coefficients = nn.Linear(c.width, c.rank * c.output_channels)

    def forward(
        self,
        input_coordinates: torch.Tensor,
        input_fields: torch.Tensor,
        query_coordinates: torch.Tensor,
        query_times: torch.Tensor,
        *,
        parameters: torch.Tensor | None = None,
        controls: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        input_weights: torch.Tensor | None = None,
        input_mask: torch.Tensor | None = None,
        input_boundary: torch.Tensor | None = None,
        query_boundary: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        if input_fields.ndim != 3 or input_fields.shape[-1] != c.input_channels:
            raise ValueError("input_fields must be [batch, nodes, input_channels]")
        batch, nodes, _ = input_fields.shape
        input_coordinates = _expanded_points(input_coordinates, batch, "input_coordinates")
        query_coordinates = _expanded_points(query_coordinates, batch, "query_coordinates")
        if input_coordinates.shape != (batch, nodes, c.spatial_dim):
            raise ValueError("input_coordinates do not match input_fields")
        if query_coordinates.shape[-1] != c.spatial_dim:
            raise ValueError("query_coordinates have an invalid spatial dimension")
        if (not torch.is_floating_point(input_coordinates)
                or not torch.isfinite(input_coordinates).all()
                or not torch.isfinite(input_fields).all()
                or not torch.isfinite(query_coordinates).all()):
            raise ValueError("input and query coordinates and fields must be finite floating-point values")
        input_fields = input_fields.to(input_coordinates)
        query_coordinates = query_coordinates.to(input_coordinates)
        query_times = _normalize_query_times(query_times, batch, input_coordinates)
        controls, events, parameters = _check_condition(
            batch, query_times, controls, events, parameters, c
        )
        if torch.any(events >= 16):
            raise ValueError("the compact DeepONet event embedding supports IDs 0 through 15")
        boundary = self._features(input_boundary, batch, nodes, c.boundary_dim,
                                  "input_boundary", input_coordinates)
        query_boundary = self._features(query_boundary, batch, query_coordinates.shape[1],
                                        c.boundary_dim, "query_boundary", query_coordinates)
        branch_parts = [self.coordinates(input_coordinates), input_fields]
        if boundary is not None:
            branch_parts.append(boundary)
        point_features = self.branch(torch.cat(branch_parts, dim=-1))
        if input_mask is None:
            mask = torch.ones((batch, nodes), dtype=torch.bool, device=input_coordinates.device)
        elif input_mask.shape == (batch, nodes) and input_mask.dtype == torch.bool:
            mask = input_mask.to(device=input_coordinates.device)
        else:
            raise ValueError("input_mask must be boolean [batch, nodes]")
        if torch.any(mask.sum(1) == 0):
            raise ValueError("each point set must have at least one valid input")
        if input_weights is None:
            weights = mask.to(input_coordinates)
        else:
            if input_weights.shape != (batch, nodes) or not torch.isfinite(input_weights).all():
                raise ValueError("input_weights must be finite with shape [batch, nodes]")
            weights = input_weights.to(input_coordinates)
            if torch.any(weights[mask] <= 0):
                raise ValueError("valid input nodes need positive quadrature weights")
            weights = torch.where(mask, weights, torch.zeros_like(weights))
        point_features = point_features * mask.unsqueeze(-1).to(point_features)
        branch = (point_features * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True)
        coefficients = self.branch_coefficients(branch).view(batch, c.rank, c.output_channels)
        predictions = []
        for time_index in range(query_times.shape[1]):
            time = query_times[:, time_index]
            time_features = self.query_time(time[:, None])
            query_parts = [
                self.coordinates(query_coordinates),
                time_features[:, None, :].expand(-1, query_coordinates.shape[1], -1),
            ]
            if query_boundary is not None:
                query_parts.append(query_boundary)
            event_onehot = torch.nn.functional.one_hot(
                events[:, time_index] + 1, num_classes=17
            ).to(query_coordinates)
            condition = torch.cat((controls[:, time_index], parameters, event_onehot), dim=-1)
            condition = condition[:, None, :].expand(-1, query_coordinates.shape[1], -1)
            trunk = self.trunk(torch.cat((*query_parts, condition), dim=-1))
            predictions.append(torch.einsum("bqr,brc->bqc", trunk, coefficients))
        return torch.stack(predictions, dim=1)

    def _features(self, values, batch, points, channels, name, reference):
        if channels == 0:
            if values is not None and values.shape[-1] != 0:
                raise ValueError(f"{name} supplied but boundary_dim=0")
            return None
        if values is None:
            return reference.new_zeros((batch, points, channels))
        if values.ndim == 2:
            values = values.unsqueeze(0)
        if values.shape != (batch, points, channels) or not torch.isfinite(values).all():
            raise ValueError(f"{name} must be finite with shape [batch, points, boundary_dim]")
        return values.to(reference)


class GraphNeuralOperator(nn.Module):
    """Local graph encoder with continuous nearest-neighbor field queries."""

    def __init__(self, config: PointOperatorConfig) -> None:
        super().__init__()
        c = config
        self.config = c
        self.coordinates = FourierFeatures(c.spatial_dim, c.fourier_bands)
        self.query_time = FourierFeatures(1, c.fourier_bands)
        self.lift = nn.Sequential(
            nn.Linear(self.coordinates.output_dim + c.input_channels + c.boundary_dim, c.width),
            nn.GELU(), nn.Linear(c.width, c.width),
        )
        self.graph_layers = nn.ModuleList(
            [GraphResidualLayer(c.width, c.spatial_dim) for _ in range(c.graph_layers)]
        )
        query_dim = (c.width + self.coordinates.output_dim + self.query_time.output_dim
                     + c.boundary_dim + c.parameter_dim + c.control_dim + 17)
        self.query = nn.Sequential(
            nn.Linear(query_dim, c.width), nn.GELU(), nn.Linear(c.width, c.width),
            nn.GELU(), nn.Linear(c.width, c.output_channels),
        )

    def forward(
        self,
        input_coordinates: torch.Tensor,
        input_fields: torch.Tensor,
        query_coordinates: torch.Tensor,
        query_times: torch.Tensor,
        *,
        parameters: torch.Tensor | None = None,
        controls: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        input_weights: torch.Tensor | None = None,
        input_boundary: torch.Tensor | None = None,
        query_boundary: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        input_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        if input_fields.ndim != 3 or input_fields.shape[-1] != c.input_channels:
            raise ValueError("input_fields must be [batch, nodes, input_channels]")
        batch, nodes, _ = input_fields.shape
        input_coordinates = _expanded_points(input_coordinates, batch, "input_coordinates")
        query_coordinates = _expanded_points(query_coordinates, batch, "query_coordinates")
        if input_coordinates.shape != (batch, nodes, c.spatial_dim):
            raise ValueError("input_coordinates do not match input_fields")
        if query_coordinates.shape[-1] != c.spatial_dim:
            raise ValueError("query_coordinates have an invalid spatial dimension")
        if (not torch.is_floating_point(input_coordinates)
                or not torch.isfinite(input_coordinates).all()
                or not torch.isfinite(input_fields).all()
                or not torch.isfinite(query_coordinates).all()):
            raise ValueError("input and query coordinates and fields must be finite floating-point values")
        input_fields = input_fields.to(input_coordinates)
        query_coordinates = query_coordinates.to(input_coordinates)
        query_times = _normalize_query_times(query_times, batch, input_coordinates)
        controls, events, parameters = _check_condition(
            batch, query_times, controls, events, parameters, c
        )
        if torch.any(events >= 16):
            raise ValueError("the compact graph event embedding supports IDs 0 through 15")
        if input_mask is None:
            mask = torch.ones((batch, nodes), dtype=torch.bool, device=input_coordinates.device)
        else:
            if input_mask.shape != (batch, nodes) or input_mask.dtype != torch.bool:
                raise ValueError("input_mask must be boolean [batch, nodes]")
            mask = input_mask.to(device=input_coordinates.device)
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("each graph requires at least one valid input node")
        boundary = self._features(input_boundary, batch, nodes, c.boundary_dim,
                                  "input_boundary", input_coordinates)
        query_boundary = self._features(query_boundary, batch, query_coordinates.shape[1],
                                        c.boundary_dim, "query_boundary", query_coordinates)
        pieces = [self.coordinates(input_coordinates), input_fields]
        if boundary is not None:
            pieces.append(boundary)
        node_features = self.lift(torch.cat(pieces, dim=-1)) * mask.unsqueeze(-1).to(input_fields)
        if edge_index is None:
            distance = torch.cdist(input_coordinates, input_coordinates)
            distance = distance.masked_fill(~mask[:, None, :], torch.inf)
            neighbor_count = min(c.nearest_nodes + 1, nodes)
            neighbors = distance.topk(neighbor_count, largest=False).indices
            source = torch.arange(nodes, device=input_coordinates.device).view(1, nodes, 1).expand_as(neighbors)
            batch_indices = torch.arange(batch, device=input_coordinates.device).view(batch, 1, 1)
            neighbor_mask = mask[batch_indices, neighbors]
            keep = (neighbors != source) & mask.unsqueeze(-1) & neighbor_mask & torch.isfinite(
                distance.gather(2, neighbors)
            )
            # Rebuild a padded per-batch edge tensor, preserving batch ownership.
            edge_batches = []
            for batch_index in range(batch):
                edge_batches.append(torch.stack((source[batch_index][keep[batch_index]],
                                                neighbors[batch_index][keep[batch_index]])))
            max_edges = max((edge.shape[1] for edge in edge_batches), default=0)
            padded = torch.full((batch, 2, max_edges), -1, dtype=torch.long,
                                device=input_coordinates.device)
            for batch_index, edge in enumerate(edge_batches):
                padded[batch_index, :, :edge.shape[1]] = edge
            edge_index = padded
        for layer in self.graph_layers:
            node_features = layer(node_features, input_coordinates, edge_index, mask)

        distances = torch.cdist(query_coordinates, input_coordinates)
        distances = distances.masked_fill(~mask[:, None, :], torch.inf)
        nearest_count = min(c.nearest_nodes, nodes)
        nearest_distances, nearest_indices = distances.topk(nearest_count, largest=False)
        selected = node_features.unsqueeze(1).expand(-1, query_coordinates.shape[1], -1, -1)
        selected = torch.gather(selected, 2,
                                nearest_indices.unsqueeze(-1).expand(-1, -1, -1, c.width))
        weights = 1.0 / nearest_distances.clamp_min(1e-6)
        interpolation = (selected * weights.unsqueeze(-1)).sum(2) / weights.sum(2, keepdim=True)
        predictions = []
        for time_index in range(query_times.shape[1]):
            time = query_times[:, time_index]
            time_features = self.query_time(time[:, None])[:, None, :].expand(
                -1, query_coordinates.shape[1], -1
            )
            event_onehot = torch.nn.functional.one_hot(
                events[:, time_index] + 1, num_classes=17
            ).to(query_coordinates)
            condition = torch.cat((controls[:, time_index], parameters, event_onehot), dim=-1)
            condition = condition[:, None, :].expand(-1, query_coordinates.shape[1], -1)
            query_parts = [interpolation, self.coordinates(query_coordinates), time_features, condition]
            if query_boundary is not None:
                query_parts.append(query_boundary)
            predictions.append(self.query(torch.cat(query_parts, dim=-1)))
        return torch.stack(predictions, dim=1)

    def _features(self, values, batch, points, channels, name, reference):
        if channels == 0:
            if values is not None and values.shape[-1] != 0:
                raise ValueError(f"{name} supplied but boundary_dim=0")
            return None
        if values is None:
            return reference.new_zeros((batch, points, channels))
        if values.ndim == 2:
            values = values.unsqueeze(0)
        if values.shape != (batch, points, channels) or not torch.isfinite(values).all():
            raise ValueError(f"{name} must be finite with shape [batch, points, boundary_dim]")
        return values.to(reference)


class SpectralConv1d(nn.Module):
    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        if width < 1 or modes < 1:
            raise ValueError("width and modes must be positive")
        scale = 1.0 / (width * width)
        self.modes = modes
        self.weight = nn.Parameter(
            scale * torch.randn(width, width, modes, dtype=torch.cfloat)
        )
        self.local = nn.Conv1d(width, width, kernel_size=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        frequency = torch.fft.rfft(values, dim=-1, norm="ortho")
        output = torch.zeros_like(frequency)
        keep = min(self.modes, frequency.shape[-1])
        output[:, :, :keep] = torch.einsum(
            "bik,iok->bok", frequency[:, :, :keep], self.weight[:, :, :keep].to(frequency)
        )
        return torch.fft.irfft(output, n=values.shape[-1], dim=-1, norm="ortho") + self.local(values)


class RegularGridFNO(nn.Module):
    """Regular-grid Fourier baseline, shared by 1D/2D spatial tasks.

    It maps one observed input field to requested future fields in one shot.
    It is intentionally non-recurrent, making long-horizon differences visible
    in the same shared task table.
    """

    def __init__(
        self,
        *,
        spatial_dim: int,
        input_channels: int,
        output_channels: int,
        control_dim: int = 0,
        parameter_dim: int = 0,
        event_types: int = 16,
        width: int = 32,
        modes: int = 12,
        layers: int = 4,
        fourier_bands: int = 5,
    ) -> None:
        super().__init__()
        if spatial_dim not in (1, 2):
            raise ValueError("RegularGridFNO supports one- or two-dimensional spatial grids")
        if min(input_channels, output_channels, width, modes, layers, event_types) < 1:
            raise ValueError("channel, width, mode, layer, and event sizes must be positive")
        if width % 4:
            raise ValueError("width must be divisible by four for GroupNorm")
        self.spatial_dim = int(spatial_dim)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.control_dim = int(control_dim)
        self.parameter_dim = int(parameter_dim)
        self.event_types = int(event_types)
        self.width = int(width)
        self.coordinate_features = FourierFeatures(spatial_dim, fourier_bands)
        self.time_features = FourierFeatures(1, fourier_bands)
        conv = nn.Conv1d if spatial_dim == 1 else nn.Conv2d
        self.lift = conv(input_channels + self.coordinate_features.output_dim, width, kernel_size=1)
        self.condition = nn.Sequential(
            nn.Linear(self.time_features.output_dim + control_dim + parameter_dim + event_types + 1,
                      width),
            nn.GELU(), nn.Linear(width, width),
        )
        if spatial_dim == 1:
            self.spectral_layers = nn.ModuleList([SpectralConv1d(width, modes) for _ in range(layers)])
        else:
            self.spectral_layers = nn.ModuleList(
                [SpectralConv2d(width, modes, modes) for _ in range(layers)]
            )
        self.norms = nn.ModuleList([nn.GroupNorm(4, width) for _ in range(layers)])
        self.projection = nn.Sequential(
            conv(width, width, kernel_size=1), nn.GELU(), conv(width, output_channels, kernel_size=1)
        )

    def forward(
        self,
        input_grid: torch.Tensor,
        query_times: torch.Tensor,
        *,
        controls: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        parameters: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_grid.ndim != self.spatial_dim + 2 or input_grid.shape[1] != self.input_channels:
            raise ValueError("input_grid has an invalid batch/channel/spatial shape")
        if not torch.isfinite(input_grid).all():
            raise ValueError("input_grid contains non-finite values")
        batch = input_grid.shape[0]
        query_times = _normalize_query_times(query_times, batch, input_grid)
        if controls is None:
            controls = input_grid.new_zeros((batch, query_times.shape[1], self.control_dim))
        if controls.shape != (batch, query_times.shape[1], self.control_dim):
            raise ValueError("controls have an invalid shape")
        if not torch.isfinite(controls).all():
            raise ValueError("controls must be finite")
        controls = controls.to(input_grid)
        if parameters is None:
            parameters = input_grid.new_zeros((batch, self.parameter_dim))
        if parameters.shape != (batch, self.parameter_dim):
            raise ValueError("parameters have an invalid shape")
        if not torch.isfinite(parameters).all():
            raise ValueError("parameters must be finite")
        parameters = parameters.to(input_grid)
        if events is None:
            events = torch.full((batch, query_times.shape[1]), -1, dtype=torch.long,
                                device=input_grid.device)
        elif events.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("events must contain integer IDs")
        else:
            events = events.to(device=input_grid.device, dtype=torch.long)
        if events.shape != (batch, query_times.shape[1]) or torch.any(events < -1) \
                or torch.any(events >= self.event_types):
            raise ValueError("events must be -1 or configured integer IDs")

        coordinate_axes = [
            torch.linspace(-1.0, 1.0, size, dtype=input_grid.dtype, device=input_grid.device)
            for size in input_grid.shape[2:]
        ]
        mesh = torch.meshgrid(*coordinate_axes, indexing="ij")
        coordinate_grid = torch.stack(mesh, dim=-1)
        features = self.coordinate_features(coordinate_grid).movedim(-1, 0)
        features = features.unsqueeze(0).expand(batch, -1, *input_grid.shape[2:])
        hidden_base = self.lift(torch.cat((input_grid, features), dim=1))

        output = []
        for time_index in range(query_times.shape[1]):
            event_onehot = torch.nn.functional.one_hot(
                events[:, time_index].long() + 1, num_classes=self.event_types + 1
            ).to(input_grid)
            condition = torch.cat((
                self.time_features(query_times[:, time_index, None]),
                controls[:, time_index], parameters, event_onehot,
            ), dim=-1)
            hidden = hidden_base + self.condition(condition).view(
                batch, self.width, *([1] * self.spatial_dim)
            )
            for layer, norm in zip(self.spectral_layers, self.norms):
                hidden = norm(torch.nn.functional.gelu(layer(hidden)))
            output.append(self.projection(hidden))
        return torch.stack(output, dim=1)


class RegularGridPointAdapter:
    """Fixed point-to-grid and grid-to-point interpolation for regular-grid models.

    ``grid_shape`` follows tensor order: ``(length,)`` in 1D and
    ``(height, width)`` in 2D. ``bounds`` follows coordinate order: ``(x,)``
    or ``(x, y)``, with each entry given as ``(lower, upper)``. Inputs are
    rasterized by inverse-distance weighting over a fixed number of nearest
    valid points. Grid predictions are returned at shared query points by
    linear (1D) or bilinear (2D) interpolation with border extension outside
    the grid bounds. The adapter has no fitted parameters.
    """

    def __init__(
        self,
        grid_shape: Sequence[int],
        bounds: Sequence[Sequence[float]],
        *,
        neighbors: int = 8,
        power: float = 2.0,
    ) -> None:
        self.grid_shape = tuple(int(size) for size in grid_shape)
        self.bounds = tuple((float(bound[0]), float(bound[1])) for bound in bounds)
        self.spatial_dim = len(self.grid_shape)
        self.neighbors = int(neighbors)
        self.power = float(power)
        if self.spatial_dim not in (1, 2) or len(self.bounds) != self.spatial_dim:
            raise ValueError("grid_shape and bounds must describe the same 1D or 2D domain")
        if min(self.grid_shape) < 2 or self.neighbors < 1 or self.power <= 0:
            raise ValueError("grid sizes must be >=2, neighbors positive, and power positive")
        if any(not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo
               for lo, hi in self.bounds):
            raise ValueError("each coordinate bound must be finite and increasing")

    def _bounds_tensor(self, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bounds = reference.new_tensor(self.bounds)
        return bounds[:, 0], bounds[:, 1]

    def grid_coordinates(self, reference: torch.Tensor) -> torch.Tensor:
        """Return grid node coordinates as ``[grid_nodes, spatial_dim]``."""
        lower, upper = self._bounds_tensor(reference)
        coordinate_axes = []
        for dimension in range(self.spatial_dim):
            tensor_axis = self.spatial_dim - 1 - dimension
            coordinate_axes.append(torch.linspace(
                lower[dimension], upper[dimension], self.grid_shape[tensor_axis],
                dtype=reference.dtype, device=reference.device,
            ))
        mesh_in_tensor_order = torch.meshgrid(*reversed(coordinate_axes), indexing="ij")
        coordinates = torch.stack(tuple(reversed(mesh_in_tensor_order)), dim=-1)
        return coordinates.reshape(-1, self.spatial_dim)

    @staticmethod
    def _batch_points(values: torch.Tensor, batch: int, name: str) -> torch.Tensor:
        return _expanded_points(values, batch, name)

    def rasterize(
        self,
        input_coordinates: torch.Tensor,
        input_fields: torch.Tensor,
        *,
        input_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Rasterize sampled fields into ``[batch, channels, *grid_shape]``."""
        if input_fields.ndim != 3 or not torch.is_floating_point(input_fields):
            raise ValueError("input_fields must be floating-point [batch, points, channels]")
        batch, points, channels = input_fields.shape
        if points < 1 or channels < 1:
            raise ValueError("input_fields must contain at least one point and channel")
        coordinates = self._batch_points(input_coordinates, batch, "input_coordinates")
        if coordinates.shape != (batch, points, self.spatial_dim):
            raise ValueError("input_coordinates do not match input_fields or adapter dimension")
        coordinates = coordinates.to(input_fields)
        if input_mask is None:
            mask = torch.ones((batch, points), dtype=torch.bool, device=input_fields.device)
        elif input_mask.shape == (batch, points) and input_mask.dtype == torch.bool:
            mask = input_mask.to(device=input_fields.device)
        else:
            raise ValueError("input_mask must be boolean [batch, input_points]")
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("each point set must contain at least one valid input")
        if (not torch.isfinite(coordinates[mask]).all()
                or not torch.isfinite(input_fields[mask]).all()):
            raise ValueError("valid input coordinates and fields must be finite")

        # Replace padded values before distance calculations so masked NaNs do
        # not leak through arithmetic such as NaN * 0.
        coordinates = torch.where(mask.unsqueeze(-1), coordinates, torch.zeros_like(coordinates))
        fields = torch.where(mask.unsqueeze(-1), input_fields, torch.zeros_like(input_fields))
        lower, upper = self._bounds_tensor(coordinates)
        scale = upper - lower
        normalized_coordinates = (coordinates - lower) / scale
        grid_coordinates = self.grid_coordinates(coordinates)
        normalized_grid = (grid_coordinates - lower) / scale
        distances = torch.cdist(normalized_grid.unsqueeze(0).expand(batch, -1, -1),
                                normalized_coordinates)
        distances = distances.masked_fill(~mask[:, None, :], torch.inf)
        count = min(self.neighbors, points)
        nearest_distances, nearest_indices = distances.topk(count, dim=-1, largest=False)
        expanded_fields = fields[:, None, :, :].expand(-1, normalized_grid.shape[0], -1, -1)
        selected_fields = torch.gather(
            expanded_fields, 2,
            nearest_indices.unsqueeze(-1).expand(-1, -1, -1, channels),
        )
        exact = nearest_distances <= torch.finfo(nearest_distances.dtype).eps
        exact_weights = exact.to(fields.dtype)
        exact_weights = exact_weights / exact_weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        inverse = torch.where(
            torch.isfinite(nearest_distances),
            nearest_distances.clamp_min(torch.finfo(nearest_distances.dtype).eps).pow(-self.power),
            torch.zeros_like(nearest_distances),
        )
        inverse = inverse / inverse.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(inverse.dtype).tiny
        )
        weights = torch.where(exact.any(dim=-1, keepdim=True), exact_weights, inverse)
        grid_values = (selected_fields * weights.unsqueeze(-1)).sum(dim=2)
        return grid_values.transpose(1, 2).reshape(batch, channels, *self.grid_shape)

    def sample(
        self,
        field_grid: torch.Tensor,
        query_coordinates: torch.Tensor,
    ) -> torch.Tensor:
        """Sample ``[batch, times, channels, *grid_shape]`` at shared queries.

        ``query_coordinates`` may be ``[queries, dim]``, ``[batch, queries, dim]``,
        or ``[batch, times, queries, dim]``. The result is ``[batch, times,
        queries, channels]``.
        """
        expected_ndim = self.spatial_dim + 3
        if field_grid.ndim != expected_ndim or tuple(field_grid.shape[-self.spatial_dim:]) != self.grid_shape:
            raise ValueError("field_grid must be [batch, times, channels, *grid_shape]")
        if not torch.is_floating_point(field_grid) or not torch.isfinite(field_grid).all():
            raise ValueError("field_grid must contain finite floating-point values")
        batch, times, channels = field_grid.shape[:3]
        if query_coordinates.ndim == 2:
            query_coordinates = query_coordinates.unsqueeze(0).unsqueeze(0)
        elif query_coordinates.ndim == 3:
            query_coordinates = query_coordinates.unsqueeze(1)
        if (query_coordinates.ndim != 4 or query_coordinates.shape[0] not in (1, batch)
                or query_coordinates.shape[1] not in (1, times)
                or query_coordinates.shape[-1] != self.spatial_dim):
            raise ValueError("query_coordinates must be [Q,D], [B,Q,D], or [B,T,Q,D]")
        if query_coordinates.shape[0] == 1 and batch > 1:
            query_coordinates = query_coordinates.expand(batch, -1, -1, -1)
        if query_coordinates.shape[1] == 1 and times > 1:
            query_coordinates = query_coordinates.expand(-1, times, -1, -1)
        if not torch.isfinite(query_coordinates).all():
            raise ValueError("query_coordinates must be finite")

        lower, upper = self._bounds_tensor(field_grid)
        normalized = 2.0 * (query_coordinates.to(field_grid) - lower) / (upper - lower) - 1.0
        flat_grid = field_grid.reshape(batch * times, channels, *self.grid_shape)
        points = normalized.reshape(batch * times, -1, self.spatial_dim)
        if self.spatial_dim == 1:
            length = self.grid_shape[0]
            location = ((points[..., 0] + 1.0) * 0.5 * (length - 1)).clamp(0, length - 1)
            lower_index = location.floor().to(torch.long)
            upper_index = (lower_index + 1).clamp_max(length - 1)
            fraction = (location - lower_index.to(location.dtype)).unsqueeze(1)
            lower_value = torch.gather(
                flat_grid, 2, lower_index[:, None, :].expand(-1, channels, -1)
            )
            upper_value = torch.gather(
                flat_grid, 2, upper_index[:, None, :].expand(-1, channels, -1)
            )
            sampled = lower_value * (1.0 - fraction) + upper_value * fraction
        else:
            height, width = self.grid_shape
            x_location = ((points[..., 0] + 1.0) * 0.5 * (width - 1)).clamp(0, width - 1)
            y_location = ((points[..., 1] + 1.0) * 0.5 * (height - 1)).clamp(0, height - 1)
            x0 = x_location.floor().to(torch.long)
            y0 = y_location.floor().to(torch.long)
            x1 = (x0 + 1).clamp_max(width - 1)
            y1 = (y0 + 1).clamp_max(height - 1)
            x_fraction = (x_location - x0.to(x_location.dtype)).unsqueeze(1)
            y_fraction = (y_location - y0.to(y_location.dtype)).unsqueeze(1)
            flat_values = flat_grid.reshape(batch * times, channels, height * width)

            def gather(y_index: torch.Tensor, x_index: torch.Tensor) -> torch.Tensor:
                linear = (y_index * width + x_index)[:, None, :].expand(-1, channels, -1)
                return torch.gather(flat_values, 2, linear)

            v00 = gather(y0, x0)
            v01 = gather(y0, x1)
            v10 = gather(y1, x0)
            v11 = gather(y1, x1)
            top = v00 * (1.0 - x_fraction) + v01 * x_fraction
            bottom = v10 * (1.0 - x_fraction) + v11 * x_fraction
            sampled = top * (1.0 - y_fraction) + bottom * y_fraction
        return sampled.transpose(1, 2).reshape(batch, times, -1, channels)


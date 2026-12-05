"""Geometry-aware, event-conditioned hierarchical recurrent neural operator.

The interface consumes sampled input fields on point sets or meshes and
returns fields at caller-selected spatial coordinates and time points. Mesh
connectivity is optional and can differ by batch member through padded edge
indices. This is an experimental general-purpose branch; it does not change
the established SMA HRO checkpoints or their loading API.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class HROGeneralConfig:
    spatial_dim: int
    input_channels: int
    output_channels: int
    parameter_dim: int = 0
    control_dim: int = 0
    boundary_dim: int = 0
    width: int = 64
    latent_tokens: int = 16
    attention_heads: int = 4
    attention_layers: int = 2
    fourier_bands: int = 6
    event_types: int = 4
    local_graph_layers: int = 1
    direct_time_branch: bool = False
    local_query_skip: bool = False
    local_query_relative: bool = False
    local_raw_field: bool = False
    local_raw_output: bool = False
    local_relative_fourier: bool = False
    local_time_gate: bool = False
    residual_output: bool = False
    local_neighbors: int = 8

    def __post_init__(self) -> None:
        positive = (
            self.spatial_dim,
            self.input_channels,
            self.output_channels,
            self.width,
            self.latent_tokens,
            self.attention_heads,
            self.attention_layers,
        )
        if min(positive) < 1:
            raise ValueError("spatial, channel, width, token, and attention dimensions must be positive")
        if self.width % self.attention_heads:
            raise ValueError("width must be divisible by attention_heads")
        if min(self.parameter_dim, self.control_dim, self.boundary_dim,
               self.fourier_bands, self.event_types, self.local_graph_layers,
               self.local_neighbors) < 0:
            raise ValueError("optional dimensions and layer counts must be nonnegative")
        if self.local_neighbors < 1:
            raise ValueError("local_neighbors must be positive")


def make_hro_general_config(
    *,
    spatial_dim: int,
    input_channels: int,
    output_channels: int,
    variant: str = "control",
    transient: bool = False,
    parameter_dim: int = 0,
    control_dim: int = 0,
    boundary_dim: int = 0,
) -> HROGeneralConfig:
    """Construct a named HRO configuration used by the cross-PDE screens.

    The control configuration matches the original pilot.  The capacity
    configuration is parameter matched to the 2D FNO pilot, while the three
    named variants add one architectural change at a time.
    """
    common = dict(
        spatial_dim=spatial_dim,
        input_channels=input_channels,
        output_channels=output_channels,
        parameter_dim=parameter_dim,
        control_dim=control_dim,
        boundary_dim=boundary_dim,
        event_types=4,
        attention_heads=4,
    )
    if variant == "control":
        return HROGeneralConfig(
            **common,
            width=16,
            latent_tokens=8,
            attention_layers=2,
            fourier_bands=4,
            local_graph_layers=1,
            local_neighbors=8,
        )
    if variant not in {
        "capacity_balanced",
        "capacity_direct_time",
        "capacity_local_skip",
        "capacity_local_relative",
        "capacity_local_field",
        "capacity_local_skip_field",
        "capacity_local_skip_field_wide_stencil",
        "capacity_local_skip_field_wider_stencil",
        "capacity_direct_time_local_skip_field",
        "capacity_local_skip_field_time_gate",
        "capacity_local_skip_field_residual",
        "capacity_local_output",
        "capacity_local_fourier_field",
        "capacity_transient_residual",
    }:
        raise ValueError(f"unsupported HRO variant {variant!r}")
    return HROGeneralConfig(
        **common,
        width=32,
        latent_tokens=16,
        attention_layers=4,
        fourier_bands=6,
        local_graph_layers=2,
        direct_time_branch=variant in {
            "capacity_direct_time", "capacity_direct_time_local_skip_field"
        },
        local_query_skip=variant in {
            "capacity_local_skip", "capacity_local_skip_field",
            "capacity_local_skip_field_wide_stencil", "capacity_local_skip_field_wider_stencil",
            "capacity_local_skip_field_residual", "capacity_direct_time_local_skip_field",
            "capacity_local_skip_field_time_gate",
        },
        local_query_relative=variant in {
            "capacity_local_relative", "capacity_local_field", "capacity_local_skip_field",
            "capacity_local_skip_field_residual", "capacity_local_skip_field_wide_stencil",
            "capacity_local_skip_field_wider_stencil",
            "capacity_direct_time_local_skip_field",
            "capacity_local_skip_field_time_gate",
            "capacity_local_output",
            "capacity_local_fourier_field",
        },
        # The Fourier-local variant is intended to augment the same gathered
        # raw input values used by ``capacity_local_field`` with relative
        # coordinate features.  Keep both paths enabled so the comparison
        # isolates the geometric encoding rather than silently dropping the
        # local field signal.
        local_raw_field=variant in {
            "capacity_local_field", "capacity_local_skip_field",
            "capacity_local_skip_field_wide_stencil", "capacity_local_skip_field_wider_stencil",
            "capacity_local_skip_field_residual",
            "capacity_direct_time_local_skip_field",
            "capacity_local_skip_field_time_gate",
            "capacity_local_fourier_field"
        },
        local_raw_output=variant == "capacity_local_output",
        local_relative_fourier=variant == "capacity_local_fourier_field",
        local_time_gate=variant == "capacity_local_skip_field_time_gate",
        residual_output=variant in {
            "capacity_transient_residual", "capacity_local_skip_field_residual"
        } and transient,
        local_neighbors=(
            24 if variant == "capacity_local_skip_field_wider_stencil" else
            16 if variant == "capacity_local_skip_field_wide_stencil" else 8
        ),
    )


class FourierFeatures(nn.Module):
    """Fixed coordinate/time Fourier features with a retained linear path."""

    def __init__(self, dimensions: int, bands: int) -> None:
        super().__init__()
        self.dimensions = int(dimensions)
        self.bands = int(bands)
        frequencies = math.pi * torch.pow(2.0, torch.arange(bands, dtype=torch.float32))
        self.register_buffer("frequencies", frequencies, persistent=True)

    @property
    def output_dim(self) -> int:
        return self.dimensions * (1 + 2 * self.bands)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[-1] != self.dimensions:
            raise ValueError(f"expected final dimension {self.dimensions}, got {values.shape[-1]}")
        if self.bands == 0:
            return values
        angles = values.unsqueeze(-1) * self.frequencies.to(values)
        return torch.cat((values, torch.sin(angles).flatten(-2),
                          torch.cos(angles).flatten(-2)), dim=-1)


class GraphResidualLayer(nn.Module):
    """Local coordinate-aware messages over supplied mesh edges."""

    def __init__(self, width: int, spatial_dim: int) -> None:
        super().__init__()
        edge_dim = width + spatial_dim + 1
        self.message = nn.Sequential(
            nn.Linear(edge_dim, width), nn.GELU(), nn.Linear(width, width)
        )
        self.update = nn.Sequential(
            nn.Linear(2 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        values: torch.Tensor,
        coordinates: torch.Tensor,
        edge_index: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, nodes, width = values.shape
        if edge_index.ndim == 2:
            if edge_index.shape[0] != 2:
                raise ValueError("edge_index must have shape [2, edges] or [batch, 2, edges]")
            edge_index = edge_index.unsqueeze(0).expand(batch, -1, -1)
        if edge_index.ndim != 3 or edge_index.shape[:2] != (batch, 2):
            raise ValueError("batched edge_index must have shape [batch, 2, edges]")
        edge_index = edge_index.to(device=values.device, dtype=torch.long)
        source, target = edge_index[:, 0], edge_index[:, 1]
        source_pad, target_pad = source < 0, target < 0
        if torch.any(source_pad != target_pad):
            raise ValueError("padded graph edges must use -1 for both endpoints")
        valid = ~source_pad
        if torch.any(source[valid] >= nodes) or torch.any(target[valid] >= nodes):
            raise ValueError("edge_index references a node outside the input point set")
        if not torch.any(valid):
            return values
        batch_ids = torch.arange(batch, device=values.device).unsqueeze(1).expand_as(source)
        if (torch.any(~node_mask[batch_ids[valid], source[valid]])
                or torch.any(~node_mask[batch_ids[valid], target[valid]])):
            raise ValueError("edge_index must not connect padded or masked nodes")

        batch_offsets = torch.arange(batch, device=values.device).unsqueeze(1) * nodes
        source_global = (source + batch_offsets)[valid]
        target_global = (target + batch_offsets)[valid]
        flat_values = values.reshape(batch * nodes, width)
        flat_coordinates = coordinates.reshape(batch * nodes, coordinates.shape[-1])
        displacement = flat_coordinates[source_global] - flat_coordinates[target_global]
        distance = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
        message_input = torch.cat((flat_values[source_global], displacement, distance), dim=-1)
        messages = self.message(message_input)
        aggregate = torch.zeros_like(flat_values)
        degree = torch.zeros((batch * nodes, 1), dtype=values.dtype, device=values.device)
        aggregate.index_add_(0, target_global, messages)
        degree.index_add_(0, target_global, torch.ones_like(distance))
        aggregate = aggregate / degree.clamp_min(1.0)
        update = self.update(torch.cat((flat_values, aggregate), dim=-1))
        result = self.norm(flat_values + update).reshape(batch, nodes, width)
        return result * node_mask.unsqueeze(-1).to(result)


class WeightedLatentPool(nn.Module):
    """Attention pooling whose scores account for point quadrature weights."""

    def __init__(self, width: int, token_count: int, heads: int) -> None:
        super().__init__()
        self.width = width
        self.token_count = token_count
        self.heads = heads
        self.head_width = width // heads
        self.latents = nn.Parameter(torch.randn(token_count, width) / math.sqrt(width))
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        nodes: torch.Tensor,
        weights: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, node_count, _ = nodes.shape
        query = self.latents.unsqueeze(0).expand(batch, -1, -1)
        query = self.query(query).view(batch, self.token_count, self.heads, self.head_width).transpose(1, 2)
        key = self.key(nodes).view(batch, node_count, self.heads, self.head_width).transpose(1, 2)
        value = self.value(nodes).view(batch, node_count, self.heads, self.head_width).transpose(1, 2)
        score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_width)
        log_weight = torch.log(weights.clamp_min(torch.finfo(weights.dtype).tiny))
        score = score + log_weight[:, None, None, :]
        score = score.masked_fill(~node_mask[:, None, None, :], torch.finfo(score.dtype).min)
        attention = torch.softmax(score, dim=-1)
        pooled = torch.matmul(attention, value).transpose(1, 2).reshape(
            batch, self.token_count, self.width
        )
        return self.norm(query.transpose(1, 2).reshape(batch, self.token_count, self.width)
                         + self.output(pooled))


class LatentBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        normalized = self.norm_attention(values)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        values = values + attended
        return values + self.mlp(self.norm_mlp(values))


class EventConditionedLatentStep(nn.Module):
    """Advance token state and persistent memory using dt, controls, and events."""

    def __init__(self, config: HROGeneralConfig) -> None:
        super().__init__()
        width = config.width
        self.control_dim = config.control_dim
        self.event_types = config.event_types
        self.time_features = FourierFeatures(1, config.fourier_bands)
        self.time_projection = nn.Sequential(
            nn.Linear(self.time_features.output_dim, width), nn.GELU(), nn.Linear(width, width)
        )
        self.control_projection = (
            nn.Linear(config.control_dim, width) if config.control_dim else None
        )
        self.event_embedding = nn.Embedding(config.event_types + 1, width)
        self.token_gru = nn.GRUCell(width, width)
        self.memory_gru = nn.GRUCell(2 * width, width)
        self.memory_projection = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        delta_time: torch.Tensor,
        controls: torch.Tensor | None,
        events: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if torch.any(delta_time < 0) or not torch.isfinite(delta_time).all():
            raise ValueError("delta_time must be finite and nonnegative")
        if events.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("events must contain integer event IDs")
        if torch.any(events < -1) or torch.any(events >= self.event_types):
            raise ValueError("event IDs must be -1 (no event) or lie in [0, event_types)")

        time_embedding = self.time_projection(self.time_features(delta_time.unsqueeze(-1)))
        event_embedding = self.event_embedding(events + 1)
        context = time_embedding + event_embedding
        if self.control_projection is not None:
            if controls is None:
                raise ValueError("controls are required when control_dim is positive")
            context = context + self.control_projection(controls)
        elif controls is not None and controls.shape[-1] != 0:
            raise ValueError("controls were supplied to a model with control_dim=0")

        batch, token_count, width = tokens.shape
        token_input = (tokens + context.unsqueeze(1)).reshape(batch * token_count, width)
        updated = self.token_gru(token_input, tokens.reshape(batch * token_count, width))
        updated = updated.reshape(batch, token_count, width)
        pooled = tokens.mean(dim=1)
        next_memory = self.memory_gru(torch.cat((pooled, context), dim=-1), memory)
        next_tokens = self.norm(updated + self.memory_projection(next_memory).unsqueeze(1))
        return next_tokens, next_memory, context


class HROGeneralOperator(nn.Module):
    """Point/mesh-to-field operator with a causal event-conditioned rollout.

    Args use batch-first layouts:
      input_coordinates: [B, N, spatial_dim]
      input_fields: [B, N, input_channels]
      query_coordinates: [B, Q, spatial_dim] or [Q, spatial_dim]
      query_times: [B, T] or [T], finite and nondecreasing from time zero
      controls: [B, T, control_dim] when configured
      events: [B, T] integers; -1 means no discrete transition
      edge_index: [2, E] or padded [B, 2, E] directed mesh edges

    Output shape is [B, T, Q, output_channels].
    """

    def __init__(self, config: HROGeneralConfig) -> None:
        super().__init__()
        self.config = config
        c = config
        self.coordinate_features = FourierFeatures(c.spatial_dim, c.fourier_bands)
        self.query_time_features = FourierFeatures(1, c.fourier_bands)
        node_dim = self.coordinate_features.output_dim + c.input_channels + c.boundary_dim
        query_dim = self.coordinate_features.output_dim + self.query_time_features.output_dim + c.boundary_dim
        if c.parameter_dim:
            self.parameter_projection = nn.Linear(c.parameter_dim, c.width)
            node_dim += c.width
            query_dim += c.width
        else:
            self.parameter_projection = None
        self.node_lift = nn.Sequential(
            nn.Linear(node_dim, c.width), nn.GELU(), nn.Linear(c.width, c.width)
        )
        self.graph_layers = nn.ModuleList(
            [GraphResidualLayer(c.width, c.spatial_dim) for _ in range(c.local_graph_layers)]
        )
        self.latent_pool = WeightedLatentPool(c.width, c.latent_tokens, c.attention_heads)
        self.latent_blocks = nn.ModuleList(
            [LatentBlock(c.width, c.attention_heads) for _ in range(c.attention_layers)]
        )
        self.initial_memory = nn.Parameter(torch.zeros(c.width))
        self.dynamics = EventConditionedLatentStep(c)
        self.query_lift = nn.Sequential(
            nn.Linear(query_dim, c.width), nn.GELU(), nn.Linear(c.width, c.width)
        )
        self.query_attention = nn.MultiheadAttention(c.width, c.attention_heads,
                                                     dropout=0.0, batch_first=True)
        self.query_norm = nn.LayerNorm(c.width)
        if c.direct_time_branch:
            self.direct_time_lift = nn.Sequential(
                nn.Linear(query_dim + 2 * c.width, c.width),
                nn.GELU(),
                nn.Linear(c.width, c.width),
            )
            # Start the new path conservatively so the screened variant begins
            # close to the capacity-matched control and can learn a correction.
            self.direct_time_scale = nn.Parameter(torch.tensor(-1.5))
        else:
            self.direct_time_lift = None
            self.direct_time_scale = None
        if c.local_query_skip:
            self.local_skip_projection = nn.Sequential(
                nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, c.width)
            )
            self.local_skip_scale = nn.Parameter(torch.tensor(-1.5))
        else:
            self.local_skip_projection = None
            self.local_skip_scale = None
        if c.local_query_relative or c.local_raw_output:
            self.local_coordinate_features = FourierFeatures(
                c.spatial_dim, c.fourier_bands if c.local_relative_fourier else 0
            )
            local_coordinate_dim = self.local_coordinate_features.output_dim
            local_input_dim = c.width + local_coordinate_dim + 1
            if c.local_raw_field:
                local_input_dim += c.input_channels
            self.local_relative_lift = nn.Sequential(
                nn.Linear(local_input_dim, c.width), nn.GELU(), nn.Linear(c.width, c.width)
            )
            self.local_relative_key = nn.Linear(c.width, c.width)
            self.local_relative_value = nn.Linear(c.width, c.width)
            self.local_relative_scale = nn.Parameter(torch.tensor(-1.5))
        else:
            self.local_coordinate_features = None
            self.local_relative_lift = None
            self.local_relative_key = None
            self.local_relative_value = None
            self.local_relative_scale = None
        if c.local_raw_output:
            self.local_raw_output_lift = nn.Sequential(
                nn.Linear(c.input_channels + c.spatial_dim + 1, c.width),
                nn.GELU(),
                nn.Linear(c.width, c.width),
            )
            self.local_raw_output_scale = nn.Parameter(torch.tensor(-1.5))
        else:
            self.local_raw_output_lift = None
            self.local_raw_output_scale = None
        if c.local_time_gate:
            self.local_time_gate_lift = nn.Sequential(
                nn.Linear(1, c.width), nn.GELU(), nn.Linear(c.width, 1)
            )
            # Start at an identity multiplier: 2*sigmoid(0) = 1.
            nn.init.zeros_(self.local_time_gate_lift[-1].weight)
            nn.init.zeros_(self.local_time_gate_lift[-1].bias)
        else:
            self.local_time_gate_lift = None
        self.output_head = nn.Sequential(
            nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, c.output_channels)
        )

    @staticmethod
    def _expand_batch(values: torch.Tensor, batch: int, name: str) -> torch.Tensor:
        if values.ndim == 2:
            values = values.unsqueeze(0)
        if values.ndim != 3 or values.shape[0] not in (1, batch):
            raise ValueError(f"{name} must have shape [points, channels] or [batch, points, channels]")
        return values.expand(batch, -1, -1) if values.shape[0] == 1 and batch != 1 else values

    def _validate_optional_features(
        self,
        values: torch.Tensor | None,
        batch: int,
        points: int,
        channels: int,
        name: str,
        reference: torch.Tensor,
        *,
        allow_missing: bool = False,
    ) -> torch.Tensor | None:
        if channels == 0:
            if values is not None and values.shape[-1] != 0:
                raise ValueError(f"{name} supplied but the model was configured without it")
            return None
        if values is None:
            if allow_missing:
                return torch.zeros((batch, points, channels), dtype=reference.dtype,
                                   device=reference.device)
            raise ValueError(f"{name} is required when its configured dimension is positive")
        if values.ndim == 2:
            values = values.unsqueeze(0)
        if values.shape != (batch, points, channels):
            raise ValueError(f"{name} must have shape {(batch, points, channels)}")
        if not torch.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values")
        return values.to(reference)

    def _encode(
        self,
        input_coordinates: torch.Tensor,
        input_fields: torch.Tensor,
        input_weights: torch.Tensor | None,
        input_mask: torch.Tensor | None,
        input_boundary: torch.Tensor | None,
        parameters: torch.Tensor | None,
        edge_index: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, nodes, _ = input_coordinates.shape
        if input_mask is None:
            node_mask = torch.ones((batch, nodes), dtype=torch.bool, device=input_coordinates.device)
        else:
            if input_mask.shape != (batch, nodes) or input_mask.dtype != torch.bool:
                raise ValueError("input_mask must be a boolean [batch, input_nodes] tensor")
            node_mask = input_mask
        if torch.any(node_mask.sum(dim=1) == 0):
            raise ValueError("each input point set must contain at least one valid node")
        if input_weights is None:
            weights = node_mask.to(input_coordinates)
        else:
            if input_weights.shape != (batch, nodes) or not torch.isfinite(input_weights).all():
                raise ValueError("input_weights must be finite with shape [batch, input_nodes]")
            weights = input_weights.to(input_coordinates)
            if torch.any(weights[node_mask] <= 0):
                raise ValueError("valid input nodes must have positive quadrature weights")
            weights = torch.where(node_mask, weights, torch.zeros_like(weights))

        boundary = self._validate_optional_features(
            input_boundary, batch, nodes, self.config.boundary_dim, "input_boundary", input_coordinates
        )
        node_parts = [self.coordinate_features(input_coordinates), input_fields]
        if boundary is not None:
            node_parts.append(boundary)
        if self.parameter_projection is not None:
            if parameters is None or parameters.shape != (batch, self.config.parameter_dim):
                raise ValueError("parameters have an invalid shape or are missing")
            if not torch.isfinite(parameters).all():
                raise ValueError("parameters contain non-finite values")
            parameter_tokens = self.parameter_projection(parameters.to(input_coordinates))
            node_parts.append(parameter_tokens.unsqueeze(1).expand(-1, nodes, -1))
        elif parameters is not None and parameters.shape[-1] != 0:
            raise ValueError("parameters were supplied to a model with parameter_dim=0")

        node_tokens = self.node_lift(torch.cat(node_parts, dim=-1))
        node_tokens = node_tokens * node_mask.unsqueeze(-1).to(node_tokens)
        if edge_index is not None and self.graph_layers:
            for layer in self.graph_layers:
                node_tokens = layer(node_tokens, input_coordinates, edge_index, node_mask)
        tokens = self.latent_pool(node_tokens, weights, node_mask)
        for layer in self.latent_blocks:
            tokens = layer(tokens)
        return tokens, node_tokens, node_mask

    @staticmethod
    def _nearest_weighted_values(
        query_coordinates: torch.Tensor,
        input_coordinates: torch.Tensor,
        values: torch.Tensor,
        node_mask: torch.Tensor,
        neighbors: int,
    ) -> torch.Tensor:
        """Interpolate values at queries using a small coordinate-local stencil."""
        if values.ndim != 3:
            raise ValueError("values must have shape [batch, nodes, channels]")
        distances = torch.cdist(query_coordinates, input_coordinates)
        distances = distances.masked_fill(~node_mask[:, None, :], float("inf"))
        count = min(int(neighbors), input_coordinates.shape[1])
        nearest, indices = torch.topk(distances, count, dim=-1, largest=False)
        batch_index = torch.arange(values.shape[0], device=values.device)[:, None, None]
        gathered = values[batch_index, indices]
        weights = torch.reciprocal(nearest.clamp_min(1e-6))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.sum(gathered * weights.unsqueeze(-1), dim=-2)

    @staticmethod
    def _gather_local_values(
        query_coordinates: torch.Tensor,
        input_coordinates: torch.Tensor,
        values: torch.Tensor,
        node_mask: torch.Tensor,
        neighbors: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather a local stencil together with query-relative geometry."""
        distances = torch.cdist(query_coordinates, input_coordinates)
        distances = distances.masked_fill(~node_mask[:, None, :], float("inf"))
        count = min(int(neighbors), input_coordinates.shape[1])
        nearest, indices = torch.topk(distances, count, dim=-1, largest=False)
        batch_index = torch.arange(values.shape[0], device=values.device)[:, None, None]
        gathered = values[batch_index, indices]
        gathered_coordinates = input_coordinates[batch_index, indices]
        relative = gathered_coordinates - query_coordinates[:, :, None, :]
        valid = torch.isfinite(nearest)
        valid_values = valid.unsqueeze(-1).to(values.dtype)
        gathered = gathered * valid_values
        relative = relative * valid_values
        distance = torch.where(valid, nearest, torch.zeros_like(nearest)).unsqueeze(-1)
        return gathered, relative, distance, valid

    def _decode(
        self,
        tokens: torch.Tensor,
        local_features: torch.Tensor | None,
        query_coordinates: torch.Tensor,
        query_time: torch.Tensor,
        context: torch.Tensor,
        query_boundary: torch.Tensor | None,
        parameters: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, queries, _ = query_coordinates.shape
        time_coordinates = query_time[:, None, None].expand(batch, queries, 1)
        parts = [
            self.coordinate_features(query_coordinates),
            self.query_time_features(time_coordinates),
        ]
        if query_boundary is not None:
            parts.append(query_boundary)
        if self.parameter_projection is not None:
            assert parameters is not None
            projected = self.parameter_projection(parameters.to(query_coordinates))
            parts.append(projected[:, None, :].expand(-1, queries, -1))
        query_features = torch.cat(parts, dim=-1)
        local_time_gate = None
        if self.local_time_gate_lift is not None:
            local_time_gate = 2.0 * torch.sigmoid(
                self.local_time_gate_lift(time_coordinates)
            )
        query = self.query_lift(query_features) + context[:, None, :]
        attended, _ = self.query_attention(query, tokens, tokens, need_weights=False)
        fused = query + attended
        if self.direct_time_lift is not None:
            pooled = tokens.mean(dim=1)
            direct_input = torch.cat(
                (query_features,
                 context[:, None, :].expand(-1, queries, -1),
                 pooled[:, None, :].expand(-1, queries, -1)),
                dim=-1,
            )
            direct = self.direct_time_lift(direct_input)
            fused = fused + torch.sigmoid(self.direct_time_scale) * direct
        if self.local_skip_projection is not None:
            if local_features is None:
                raise RuntimeError("local query skip requires encoded node features")
            if isinstance(local_features, tuple):
                if len(local_features) < 6 or local_features[-1] is None:
                    raise RuntimeError("combined local query path is missing weighted skip features")
                skip_features = local_features[-1]
            else:
                skip_features = local_features
            skip_context = self.local_skip_projection(skip_features)
            if local_time_gate is not None:
                skip_context = skip_context * local_time_gate
            fused = fused + torch.sigmoid(self.local_skip_scale) * skip_context
        if self.local_relative_lift is not None:
            if local_features is None:
                raise RuntimeError("relative local query path requires local stencil features")
            local_nodes, local_relative, local_distance, local_valid, local_raw = local_features[:5]
            local_geometry = self.local_coordinate_features(local_relative)
            local_parts = [local_nodes, local_geometry, local_distance]
            if self.config.local_raw_field:
                if local_raw is None:
                    raise RuntimeError("raw local field path requires gathered input fields")
                local_parts.append(local_raw)
            local_input = torch.cat(local_parts, dim=-1)
            local_latent = self.local_relative_lift(local_input)
            local_keys = self.local_relative_key(local_latent)
            local_values = self.local_relative_value(local_latent)
            scores = torch.sum(fused[:, :, None, :] * local_keys, dim=-1)
            scores = scores / math.sqrt(self.config.width)
            scores = scores.masked_fill(~local_valid, torch.finfo(scores.dtype).min)
            local_weights = torch.softmax(scores, dim=-1)
            local_context = torch.sum(local_weights[..., None] * local_values, dim=-2)
            if local_time_gate is not None:
                local_context = local_context * local_time_gate
            fused = fused + torch.sigmoid(self.local_relative_scale) * local_context
        if self.local_raw_output_lift is not None:
            if local_features is None or local_features[4] is None:
                raise RuntimeError("raw local output path requires gathered input fields")
            _, local_relative, local_distance, local_valid, local_raw = local_features[:5]
            raw_geometry = self.local_coordinate_features(local_relative)
            raw_input = torch.cat((local_raw, raw_geometry, local_distance), dim=-1)
            raw_latent = self.local_raw_output_lift(raw_input)
            raw_weights = torch.reciprocal(local_distance.squeeze(-1).clamp_min(1e-6))
            raw_weights = raw_weights.masked_fill(~local_valid, 0.0)
            raw_weights = raw_weights / raw_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            raw_context = torch.sum(raw_weights[..., None] * raw_latent, dim=-2)
            if local_time_gate is not None:
                raw_context = raw_context * local_time_gate
            fused = fused + torch.sigmoid(self.local_raw_output_scale) * raw_context
        output = self.output_head(self.query_norm(fused))
        if self.config.residual_output:
            time_gate = query_time[:, None, None].clamp(0.0, 1.0)
            output = time_gate * output
        return output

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
        edge_index: torch.Tensor | None = None,
        preserve_aligned_initial: bool = False,
    ) -> torch.Tensor:
        c = self.config
        if input_fields.ndim != 3 or input_fields.shape[-1] != c.input_channels:
            raise ValueError("input_fields must have shape [batch, nodes, input_channels]")
        batch, nodes, _ = input_fields.shape
        input_coordinates = self._expand_batch(input_coordinates, batch, "input_coordinates")
        query_coordinates = self._expand_batch(query_coordinates, batch, "query_coordinates")
        if input_coordinates.shape[:2] != (batch, nodes) or input_coordinates.shape[-1] != c.spatial_dim:
            raise ValueError("input_coordinates do not match input_fields or spatial_dim")
        if query_coordinates.shape[-1] != c.spatial_dim:
            raise ValueError("query_coordinates have an invalid spatial dimension")
        if not torch.is_floating_point(input_fields) or not torch.is_floating_point(input_coordinates):
            raise ValueError("coordinates and fields must be floating-point tensors")
        for name, value in (("input_coordinates", input_coordinates),
                            ("input_fields", input_fields),
                            ("query_coordinates", query_coordinates)):
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")
        input_fields = input_fields.to(input_coordinates)
        if query_coordinates.device != input_coordinates.device:
            query_coordinates = query_coordinates.to(input_coordinates)

        if query_times.ndim == 1:
            query_times = query_times.unsqueeze(0).expand(batch, -1)
        if query_times.ndim != 2 or query_times.shape[0] != batch or query_times.shape[1] < 1:
            raise ValueError("query_times must have shape [times] or [batch, times]")
        query_times = query_times.to(input_coordinates)
        if not torch.isfinite(query_times).all() or torch.any(query_times < 0):
            raise ValueError("query_times must be finite and nonnegative")
        if query_times.shape[1] > 1 and torch.any(torch.diff(query_times, dim=1) <= 0):
            raise ValueError("query_times must increase strictly")

        time_count = query_times.shape[1]
        if c.control_dim:
            if controls is None or controls.shape != (batch, time_count, c.control_dim):
                raise ValueError("controls must have shape [batch, times, control_dim]")
            if not torch.isfinite(controls).all():
                raise ValueError("controls contain non-finite values")
            controls = controls.to(input_coordinates)
        elif controls is not None and controls.shape[-1] != 0:
            raise ValueError("controls were supplied to a model with control_dim=0")
        if events is None:
            events = torch.full((batch, time_count), -1, dtype=torch.long,
                                device=input_coordinates.device)
        else:
            if events.shape != (batch, time_count):
                raise ValueError("events must have shape [batch, times]")
            if events.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                raise ValueError("events must contain integer event IDs")
            events = events.to(device=input_coordinates.device, dtype=torch.long)

        query_boundary = self._validate_optional_features(
            query_boundary, batch, query_coordinates.shape[1], c.boundary_dim,
            "query_boundary", query_coordinates, allow_missing=True
        )
        parameters = None if parameters is None else parameters.to(input_coordinates)
        tokens, node_tokens, node_mask = self._encode(
            input_coordinates, input_fields, input_weights, input_mask,
            input_boundary, parameters, edge_index
        )
        local_features = None
        local_skip_features = None
        if self.local_skip_projection is not None:
            local_skip_features = self._nearest_weighted_values(
                query_coordinates,
                input_coordinates,
                node_tokens,
                node_mask,
                c.local_neighbors,
            )
        local_relative_features = None
        if self.local_relative_lift is not None:
            local_relative_features = self._gather_local_values(
                query_coordinates,
                input_coordinates,
                node_tokens,
                node_mask,
                c.local_neighbors,
            )
            local_raw = None
            if c.local_raw_field or c.local_raw_output:
                local_raw, _, _, _ = self._gather_local_values(
                    query_coordinates,
                    input_coordinates,
                    input_fields,
                    node_mask,
                    c.local_neighbors,
                )
            local_relative_features = (*local_relative_features, local_raw, local_skip_features)
            local_features = local_relative_features
        elif local_skip_features is not None:
            local_features = local_skip_features
        if c.residual_output:
            if c.input_channels != c.output_channels:
                raise ValueError("residual_output requires matching input/output channels")
        memory = self.initial_memory.to(tokens).unsqueeze(0).expand(batch, -1)
        outputs: list[torch.Tensor] = []
        previous_time = torch.zeros(batch, dtype=input_coordinates.dtype, device=input_coordinates.device)
        for index in range(time_count):
            current_time = query_times[:, index]
            delta_time = current_time - previous_time
            step_controls = None if controls is None else controls[:, index]
            tokens, memory, context = self.dynamics(
                tokens, memory, delta_time, step_controls, events[:, index]
            )
            outputs.append(self._decode(
                tokens, local_features, query_coordinates, current_time, context,
                query_boundary, parameters
            ))
            previous_time = current_time
        prediction = torch.stack(outputs, dim=1)

        if (preserve_aligned_initial and c.input_channels == c.output_channels
                and torch.allclose(query_times[:, 0], torch.zeros_like(query_times[:, 0]))
                and query_coordinates.shape[1] == nodes
                and torch.allclose(query_coordinates, input_coordinates)):
            prediction = prediction.clone()
            prediction[:, 0] = input_fields
        return prediction

    def parameter_report(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        return {"trainable": total, "total": total}


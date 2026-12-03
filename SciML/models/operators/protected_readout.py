"""Contract-safe spatial-temporal readout for an operator ensemble.

The readout is deliberately small and deterministic. It can blend a primary
operator prediction toward a fallback prediction in a declared channel,
stage, time and radial region while preserving the observed entry field at
local time zero. It is a reusable building block for a future independently
evaluated constrained readout; this module does not fit weights or decide
whether a candidate should be promoted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProtectedReadoutConfig:
    """Frozen region and blending settings for a protected readout."""

    channel_index: int = 0
    stage: int = 2
    time_start: int = 10
    time_end: int = 49
    radius_start: int = 20
    radius_end: int = 79
    strength: float = 0.5
    time_ramp: int = 0
    radius_ramp: int = 0

    def validate(self, *, time_count: int, radius_count: int, channel_count: int) -> None:
        if self.channel_index < 0 or self.channel_index >= channel_count:
            raise ValueError("channel_index is outside the prediction tensor")
        if self.stage not in (2, 4):
            raise ValueError("stage must be 2 or 4")
        if not 0 <= self.time_start <= self.time_end < time_count:
            raise ValueError("time bounds are outside the prediction tensor")
        if not 0 <= self.radius_start <= self.radius_end < radius_count:
            raise ValueError("radius bounds are outside the prediction tensor")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must lie in [0, 1]")
        if self.time_ramp < 0 or self.radius_ramp < 0:
            raise ValueError("ramps must be non-negative")


def _window_mask(
    *,
    count: int,
    start: int,
    end: int,
    ramp: int,
) -> np.ndarray:
    mask = np.zeros(count, dtype=np.float64)
    mask[start : end + 1] = 1.0
    if ramp <= 0:
        return mask
    for offset in range(1, ramp + 1):
        weight = offset / float(ramp + 1)
        left = start - offset
        right = end + offset
        if left >= 0:
            mask[left] = max(mask[left], weight)
        if right < count:
            mask[right] = max(mask[right], weight)
    return mask


def protected_readout_mask(
    *,
    stages: np.ndarray,
    config: ProtectedReadoutConfig,
    time_count: int,
    radius_count: int,
    channel_count: int,
) -> np.ndarray:
    """Return an ``(N, C, T, R)`` mask for the declared protected region."""

    stage_values = np.asarray(stages)
    if stage_values.ndim != 1:
        raise ValueError("stages must be a one-dimensional array")
    config.validate(time_count=time_count, radius_count=radius_count, channel_count=channel_count)
    time_window = _window_mask(
        count=time_count,
        start=config.time_start,
        end=config.time_end,
        ramp=config.time_ramp,
    )
    radius_window = _window_mask(
        count=radius_count,
        start=config.radius_start,
        end=config.radius_end,
        ramp=config.radius_ramp,
    )
    mask = np.zeros((len(stage_values), channel_count, time_count, radius_count), dtype=np.float64)
    selected = stage_values == config.stage
    mask[selected, config.channel_index] = time_window[:, None] * radius_window[None, :]
    # The entry plane is always protected from modification, even if a caller
    # later changes the region bounds or enables a ramp.
    mask[:, :, 0, :] = 0.0
    return mask


def apply_protected_readout(
    primary: np.ndarray,
    fallback: np.ndarray,
    stages: np.ndarray,
    config: ProtectedReadoutConfig = ProtectedReadoutConfig(),
) -> np.ndarray:
    """Blend ``primary`` toward ``fallback`` inside the protected region.

    ``strength=0`` returns the primary prediction and ``strength=1`` uses the
    fallback wherever the mask is one. The output shape is identical to the
    input shape. Neither input is modified in place.
    """

    primary_array = np.asarray(primary, dtype=np.float64)
    fallback_array = np.asarray(fallback, dtype=np.float64)
    if primary_array.ndim != 4 or fallback_array.shape != primary_array.shape:
        raise ValueError("primary and fallback must have identical (N, C, T, R) shapes")
    if not np.isfinite(primary_array).all() or not np.isfinite(fallback_array).all():
        raise ValueError("primary and fallback must contain only finite values")
    mask = protected_readout_mask(
        stages=np.asarray(stages),
        config=config,
        time_count=primary_array.shape[2],
        radius_count=primary_array.shape[3],
        channel_count=primary_array.shape[1],
    )
    if mask.shape[0] != primary_array.shape[0]:
        raise ValueError("stages and prediction rows have different lengths")
    effective = config.strength * mask
    return primary_array + effective * (fallback_array - primary_array)


__all__ = [
    "ProtectedReadoutConfig",
    "apply_protected_readout",
    "protected_readout_mask",
]

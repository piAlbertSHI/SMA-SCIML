"""Inference-time routing for parameter-conditioned HRO field readouts.

The reference HRO supplies the recurrent state trajectory and SMA readout.
Frozen HTF residual-head checkpoints are routed by an explicit condition label
and applied to selected later-cycle exchange-stage outputs. This keeps the
head bank separate from the state transition and supports adding a new route
only when a corresponding, documented condition encoding and checkpoint exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import torch

from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


class ParameterRoutedHRO:
    """Compose a joint SMA reference with condition-routed HTF readout heads.

    ``parameter_features`` maps display labels (for example, ``Parameter 1``)
    to the feature vectors expected by the frozen SMA expert head. The feature
    mapping must be chosen from documented project data; this class does not
    infer or invent physical parameter values.

    ``adapter_checkpoints`` maps the same labels to HTF time-gated residual
    checkpoints. The adapters modify only HTF fields at ``target_stage`` for
    cycles at or after ``first_routed_cycle``. State outputs, SMA fields,
    earlier-cycle HTF fields and other stages come from the reference model.
    """

    def __init__(
        self,
        reference_checkpoint: str | Path,
        adapter_checkpoints: Mapping[str, str | Path],
        parameter_features: Mapping[str, Sequence[float]],
        *,
        first_routed_cycle: int = 2,
        target_stage: int = 4,
        invariance_tolerance: float = 1e-12,
    ) -> None:
        if not adapter_checkpoints:
            raise ValueError("At least one parameter-routed HTF adapter is required")
        if set(adapter_checkpoints) != set(parameter_features):
            raise ValueError("Adapter labels and parameter-feature labels must match exactly")
        if first_routed_cycle < 1 or target_stage not in (2, 4):
            raise ValueError("Invalid cycle or exchange-stage routing rule")
        if invariance_tolerance < 0:
            raise ValueError("invariance_tolerance must be nonnegative")

        self.reference = HierarchicalStateOperator.load(reference_checkpoint)
        self.adapters = {
            label: HierarchicalStateOperator.load(path)
            for label, path in adapter_checkpoints.items()
        }
        self.parameter_features = {}
        for label, values in parameter_features.items():
            vector = torch.as_tensor(values, dtype=self.reference.feature_mean.dtype)
            if vector.ndim != 1 or vector.numel() != self.reference.config.material_context_dim:
                raise ValueError(f"Invalid parameter feature vector for {label!r}")
            if not torch.isfinite(vector).all():
                raise ValueError(f"Nonfinite parameter feature vector for {label!r}")
            self.parameter_features[label] = vector
        for label, adapter in self.adapters.items():
            if not adapter.config.decoder_fluid_time_residual_head:
                raise ValueError(f"The {label!r} checkpoint is not a time-gated HTF residual model")
        if not (self.reference.config.decoder_material_solid_stage_expert_residual_head or
                self.reference.config.decoder_material_fluid_stage_expert_residual_head):
            raise ValueError("Reference checkpoint must support material-conditioned field readout")

        self.first_routed_cycle = int(first_routed_cycle)
        self.target_stage = int(target_stage)
        self.invariance_tolerance = float(invariance_tolerance)
        self.reference.eval()
        for adapter in self.adapters.values():
            adapter.eval()

    def predict(
        self,
        initial: torch.Tensor,
        control: torch.Tensor,
        cycles: int,
        *,
        parameter_labels: Sequence[str],
        times: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> dict:
        """Run the frozen route without changing HRO state or memory dynamics."""
        labels = list(parameter_labels)
        if len(labels) != len(initial):
            raise ValueError("parameter_labels must contain one label per input case")
        unknown = sorted(set(labels) - set(self.adapters))
        if unknown:
            raise ValueError(f"No HTF adapter is registered for labels: {unknown}")
        features = torch.stack([self.parameter_features[label] for label in labels]).to(
            device=initial.device, dtype=initial.dtype,
        )

        with torch.no_grad():
            result = self.reference(
                initial, control, cycles, memory=None, times=times, positions=positions,
                material_features=features,
            )
            if "fields" not in result:
                return result
            targets = [
                index for index, (cycle, stage) in enumerate(result["field_keys"])
                if cycle >= self.first_routed_cycle and stage == self.target_stage
            ]
            if not targets:
                return result

            for label, adapter in self.adapters.items():
                indices = [index for index, case_label in enumerate(labels) if case_label == label]
                if not indices:
                    continue
                batch_indices = torch.as_tensor(indices, dtype=torch.long, device=initial.device)
                adapter_result = adapter(
                    initial.index_select(0, batch_indices),
                    control.index_select(0, batch_indices),
                    cycles,
                    memory=None,
                    times=times,
                    positions=positions,
                )
                if adapter_result.get("field_keys") != result["field_keys"]:
                    raise ValueError(f"The {label!r} adapter returned different field locations")
                state_delta = torch.max(torch.abs(
                    adapter_result["states"] - result["states"].index_select(0, batch_indices)
                ))
                if float(state_delta) > self.invariance_tolerance:
                    raise ValueError(
                        f"The {label!r} adapter changed state dynamics by {float(state_delta):.3e}"
                    )
                for field_index in targets:
                    result["fields"][batch_indices, field_index, 1] = adapter_result["fields"][:, field_index, 1]
        return result

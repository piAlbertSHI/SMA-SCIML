"""Transparent HRO checkpoint ensemble with member-dispersion readouts."""

from __future__ import annotations

from pathlib import Path

import torch

from .hierarchical_operator import HierarchicalStateOperator


class HROEnsemble:
    """Average independently trained HRO checkpoints without feedback mixing."""

    def __init__(self, members: list[HierarchicalStateOperator]):
        if len(members) < 2:
            raise ValueError("An HRO ensemble requires at least two members")
        training_ids = tuple(members[0].training_ids)
        config = members[0].config
        if any(tuple(model.training_ids) != training_ids for model in members[1:]):
            raise ValueError("HRO members must share the training-case contract")
        if any(model.config != config for model in members[1:]):
            raise ValueError("HRO members must share the operator configuration")
        self.members = list(members)
        self.training_ids = training_ids
        self.config = config

    @classmethod
    def load(cls, paths: list[str | Path]) -> "HROEnsemble":
        if len(paths) < 2:
            raise ValueError("An HRO ensemble requires at least two checkpoints")
        return cls([HierarchicalStateOperator.load(path) for path in paths])

    def eval(self) -> "HROEnsemble":
        for model in self.members:
            model.eval()
        return self

    def __call__(self, *args, **kwargs):
        self.eval()
        with torch.no_grad():
            outputs = [model(*args, **kwargs) for model in self.members]
        result = {
            "keys": outputs[0]["keys"],
            "field_keys": outputs[0].get("field_keys"),
            "member_count": len(outputs),
        }
        for key in ("states", "fields", "final_memory"):
            if key not in outputs[0]:
                continue
            values = torch.stack([output[key] for output in outputs], dim=0)
            result[key] = values.mean(dim=0)
            result[f"{key}_std"] = values.std(dim=0, unbiased=True)
        if result["field_keys"] is None:
            result.pop("field_keys")
        return result


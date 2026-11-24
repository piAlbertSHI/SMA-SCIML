"""Audit graph-operator behavior on a nonuniform query grid using existing fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .train_fno2d_existing import prepare, rmse
from SciML.models.operators.graph_operator import GraphOperatorConfig, PathGraphSpaceTimeOperator


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "evidence/experiments/graph_operator_confirmation_20261124/s20261121/model.pt"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/graph_operator_nonuniform_grid_20261124"


def _interpolate_fields(fields: np.ndarray, positions: np.ndarray) -> np.ndarray:
    source = np.linspace(0.0, 1.0, fields.shape[-1])
    flat = fields.reshape(-1, fields.shape[-1])
    interpolated = np.stack([np.interp(positions, source, row) for row in flat], axis=0)
    return interpolated.reshape(fields.shape[:-1] + (len(positions),))


def run(checkpoint: Path = DEFAULT_CHECKPOINT, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new graph nonuniform-grid audit directory")
    arrays = prepare()
    config_dict = torch.load(checkpoint, weights_only=True)
    config = GraphOperatorConfig(**config_dict["config"])
    model = PathGraphSpaceTimeOperator(config)
    model.load_state_dict(config_dict["state_dict"])
    model.eval()
    times = torch.linspace(0, 1, 50, dtype=torch.float64)
    uniform_positions = torch.linspace(0, 1, 101, dtype=torch.float64)
    nonuniform_positions = torch.linspace(0, 1, 101, dtype=torch.float64).pow(1.35)
    initial = torch.from_numpy(arrays["test_initial"])
    condition = torch.from_numpy((arrays["test_conditions"] - arrays["train_conditions"].mean(axis=0)) / np.where(arrays["train_conditions"].std(axis=0) > 0, arrays["train_conditions"].std(axis=0), 1.0))
    truth_uniform = torch.from_numpy(arrays["test_fields"])
    initial_nonuniform = torch.from_numpy(_interpolate_fields(arrays["test_initial"], nonuniform_positions.numpy()))
    truth_nonuniform = torch.from_numpy(_interpolate_fields(arrays["test_fields"].reshape(-1, 2, 50, 101), nonuniform_positions.numpy()).reshape(arrays["test_fields"].shape))
    with torch.no_grad():
        uniform_prediction = model(initial, condition, times=times, positions=uniform_positions)
        nonuniform_prediction = model(initial_nonuniform, condition, times=times, positions=nonuniform_positions)
    uniform_rmse = rmse(uniform_prediction, truth_uniform)
    nonuniform_rmse = rmse(nonuniform_prediction, truth_nonuniform)
    report = {
        "status": "verified_graph_operator_nonuniform_grid_diagnostic",
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "test_field_count": int(len(arrays["test_fields"])),
        "uniform_grid_rmse_K": uniform_rmse,
        "nonuniform_grid_rmse_K": nonuniform_rmse,
        "relative_rmse_change": float(nonuniform_rmse / uniform_rmse - 1.0),
        "entry_max_abs_error_uniform_K": float(torch.abs(uniform_prediction[:, :, 0] - torch.from_numpy(arrays["test_initial"])).max()),
        "entry_max_abs_error_nonuniform_K": float(torch.abs(nonuniform_prediction[:, :, 0] - initial_nonuniform).max()),
        "finite_uniform": bool(torch.isfinite(uniform_prediction).all()),
        "finite_nonuniform": bool(torch.isfinite(nonuniform_prediction).all()),
        "grid_definition": "positions = linspace(0,1,101)^1.35; fields and entry values linearly interpolated from existing uniform records",
        "independent_grid_truth": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "This is a nonuniform-query robustness diagnostic using interpolation of existing truth fields. It does not establish independent-grid physical generalization.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.checkpoint, args.output)
    print(json.dumps({key: report[key] for key in ("status", "uniform_grid_rmse_K", "nonuniform_grid_rmse_K", "relative_rmse_change", "fresh_solver_calls")}, indent=2))


if __name__ == "__main__":
    main()

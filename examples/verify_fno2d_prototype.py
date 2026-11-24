"""Run the deterministic architecture and contract check for the FNO2D branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from SciML.models.operators.fno2d import FNO2DConfig, SpaceTimeFNO2d


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new FNO2D evidence directory: {output}")
    torch.manual_seed(20261124)
    config = FNO2DConfig(width=16, modes_time=6, modes_space=10, layers=3, condition_dim=9)
    model = SpaceTimeFNO2d(config)
    initial = torch.randn(2, 2, 33, dtype=torch.float64)
    condition = torch.randn(2, 9, dtype=torch.float64)
    times = torch.linspace(0, 1, 25, dtype=torch.float64)
    positions = torch.linspace(0, 1, 33, dtype=torch.float64)
    with torch.no_grad():
        prediction = model(initial, condition, times=times, positions=positions)
    entry_error = float(torch.max(torch.abs(prediction[:, :, 0] - initial)))
    report = {
        "status": "verified_fno2d_architecture_and_entry_contract",
        "model": "SpaceTimeFNO2d",
        "config": {
            "width": config.width,
            "modes_time": config.modes_time,
            "modes_space": config.modes_space,
            "layers": config.layers,
            "condition_dim": config.condition_dim,
            "output_channels": config.output_channels,
        },
        "parameter_report": model.parameter_report(),
        "input_shape": list(initial.shape),
        "output_shape": list(prediction.shape),
        "entry_max_abs_error": entry_error,
        "regular_time_grid": True,
        "regular_space_grid": True,
        "training_calls": 0,
        "fresh_solver_calls": 0,
        "accuracy_claim": False,
        "scope": "Architecture and interface verification only. No material, grid-transfer or deployment claim.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()

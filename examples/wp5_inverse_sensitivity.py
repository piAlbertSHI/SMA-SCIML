"""Controlled noise and observation-position sensitivity for the WP5 teaching PINN.

This study uses the manufactured heat equation already used by the inverse
benchmark.  It fixes the model initialization, seed and normalized noise
realization while varying one observation-design factor at a time.  It does
not claim SMA material identifiability and it never calls the physical solver.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from SciML.models.v12.learning_pinn_inverse import (
    HeatInversePINN,
    analytic_sensitivity,
    exact_temperature,
    fit,
    predict,
)
from SciML.models.v12.run_learning_existing import sha, write_json


TRUE_DIFFUSIVITY = 0.12
FIT_SEED = 410
INITIAL_DIFFUSIVITY = 0.25
NOISE_LEVELS = (0.0, 0.003, 0.01, 0.03)


def observation_schemes() -> dict[str, np.ndarray]:
    times = np.asarray((0.2, 0.5, 0.8), dtype=np.float64)

    def grid(xs: tuple[float, ...]) -> np.ndarray:
        return np.asarray([(x, t) for t in times for x in xs], dtype=np.float64)

    return {
        "interior_grid": grid((0.2, 0.4, 0.6, 0.8)),
        "central_band": grid((0.35, 0.5, 0.65)),
        "near_boundary": grid((0.05, 0.15, 0.85, 0.95)),
    }


def dense_grid() -> np.ndarray:
    x, t = np.meshgrid(np.linspace(0.0, 1.0, 51), np.linspace(0.0, 1.0, 51))
    return np.column_stack((x.ravel(), t.ravel()))


def run(output: Path, *, epochs: int = 600, lbfgs_steps: int = 50) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new WP5 sensitivity directory: {output}")
    if epochs < 1 or lbfgs_steps < 0:
        raise ValueError("invalid training budget")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    schemes = observation_schemes()
    grid = dense_grid()
    truth = exact_temperature(grid[:, 0], grid[:, 1], TRUE_DIFFUSIVITY)[:, None]
    base_noise = np.random.default_rng(FIT_SEED).normal(size=(12, 1))
    records: list[dict[str, object]] = []
    protocol = {
        "status": "prepared_wp5_controlled_sensitivity",
        "learning_only": True,
        "manufactured_not_SMA": True,
        "equation": "u_t = a u_xx",
        "true_diffusivity_for_evaluation_only": TRUE_DIFFUSIVITY,
        "fit_seed": FIT_SEED,
        "initial_diffusivity": INITIAL_DIFFUSIVITY,
        "noise_levels_sd": list(NOISE_LEVELS),
        "observation_schemes": {name: values.tolist() for name, values in schemes.items()},
        "adam_epochs": epochs,
        "lbfgs_max_iterations": lbfgs_steps,
        "same_normalized_noise_direction_across_levels": True,
        "evaluation_policy": "Dense truth is evaluation-only; no dense labels enter fit or model selection",
        "fresh_solver_calls": 0,
        "source_sha256": {
            "SciML/models/v12/learning_pinn_inverse.py": sha(Path("SciML/models/v12/learning_pinn_inverse.py")),
            "examples/wp5_inverse_sensitivity.py": sha(Path(__file__)),
        },
    }
    write_json(output / "protocol.json", protocol)

    for scheme_name, coordinates in schemes.items():
        clean_observation = exact_temperature(coordinates[:, 0], coordinates[:, 1], TRUE_DIFFUSIVITY)[:, None]
        # The first 12 entries are reused for the nine-point central scheme by
        # taking a deterministic prefix. This keeps the noise direction fixed
        # while preserving a separate design-specific observation geometry.
        scheme_noise = base_noise[: len(coordinates)]
        sensitivity = analytic_sensitivity(coordinates[:, 0], coordinates[:, 1], TRUE_DIFFUSIVITY)
        for noise in NOISE_LEVELS:
            observed = clean_observation + noise * scheme_noise
            model, training = fit(
                coordinates,
                observed,
                seed=FIT_SEED,
                epochs=epochs,
                initial_diffusivity=INITIAL_DIFFUSIVITY,
                physics=True,
                lbfgs_steps=lbfgs_steps,
            )
            prediction = predict(model, grid)
            collocation = np.asarray(grid[::7], dtype=np.float64)
            residual = model.residual(torch.from_numpy(collocation).requires_grad_(True)).detach().numpy()
            identified = float(model.diffusivity.detach())
            record = {
                "scheme": scheme_name,
                "observation_count": int(len(coordinates)),
                "noise_sd": float(noise),
                "identified_diffusivity": identified,
                "relative_parameter_error": abs(identified - TRUE_DIFFUSIVITY) / TRUE_DIFFUSIVITY,
                "dense_field_rmse": float(np.sqrt(np.mean((prediction - truth) ** 2))),
                "dense_field_max_abs": float(np.max(np.abs(prediction - truth))),
                "pde_residual_rms": float(np.sqrt(np.mean(residual**2))),
                "observation_sensitivity_l2": float(np.linalg.norm(sensitivity)),
                "observation_sensitivity_min_abs": float(np.min(np.abs(sensitivity))),
                "observation_sensitivity_max_abs": float(np.max(np.abs(sensitivity))),
                "training": training,
            }
            records.append(record)

    write_json(output / "records.json", records)
    summary = {
        "status": "completed_wp5_controlled_sensitivity",
        "learning_only": True,
        "manufactured_not_SMA": True,
        "record_count": len(records),
        "records": records,
        "fresh_training_calls": len(records),
        "fresh_solver_calls": 0,
        "elapsed_seconds": time.monotonic() - started,
        "interpretation": (
            "Controlled manufactured-equation evidence for noise and observation geometry. "
            "It does not establish SMA material-parameter calibration or engineering uncertainty."
        ),
    }
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lbfgs-steps", type=int, default=50)
    args = parser.parse_args()
    report = run(args.output, epochs=args.epochs, lbfgs_steps=args.lbfgs_steps)
    print(json.dumps({key: report[key] for key in ("status", "record_count", "elapsed_seconds", "fresh_solver_calls")}, indent=2))


if __name__ == "__main__":
    main()

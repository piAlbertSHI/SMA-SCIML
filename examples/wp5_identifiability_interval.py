"""Descriptive identifiability intervals for the manufactured WP5 inverse task."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from SciML.models.v12.learning_pinn_inverse import exact_temperature, fit, predict
from SciML.models.v12.multistep_historical import sha
from .wp5_inverse_sensitivity import TRUE_DIFFUSIVITY, dense_grid, observation_schemes


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp5_identifiability_interval_20261124"
NOISE_SEEDS = (510, 511, 512, 513, 514)
NOISE_LEVELS = (0.0, 0.003, 0.01, 0.03)


def _quantiles(values: list[float]) -> dict[str, float]:
    quantiles = np.quantile(np.asarray(values, dtype=float), [0.05, 0.50, 0.95])
    return {"q05": float(quantiles[0]), "q50": float(quantiles[1]), "q95": float(quantiles[2])}


def run(output: Path = DEFAULT_OUTPUT, *, epochs: int = 300, lbfgs_steps: int = 25) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new WP5 identifiability interval directory")
    if epochs < 1 or lbfgs_steps < 0:
        raise ValueError("invalid WP5 interval budget")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    schemes = observation_schemes()
    grid = dense_grid()
    truth = exact_temperature(grid[:, 0], grid[:, 1], TRUE_DIFFUSIVITY)[:, None]
    protocol = {
        "status": "prepared_wp5_descriptive_identifiability_interval",
        "manufactured_not_SMA": True,
        "equation": "u_t = a u_xx",
        "true_diffusivity_for_evaluation_only": TRUE_DIFFUSIVITY,
        "noise_levels_sd": list(NOISE_LEVELS),
        "noise_seeds": list(NOISE_SEEDS),
        "observation_schemes": {name: values.tolist() for name, values in schemes.items()},
        "adam_epochs": epochs,
        "lbfgs_max_iterations": lbfgs_steps,
        "interval_definition": "empirical q05/q50/q95 across fixed noise seeds at each scheme/noise level",
        "no_claimed_confidence": True,
        "fresh_solver_calls": 0,
        "source_sha256": {
            "examples/wp5_identifiability_interval.py": sha(Path(__file__)),
            "examples/wp5_inverse_sensitivity.py": sha(ROOT / "examples/wp5_inverse_sensitivity.py"),
            "SciML/models/v12/learning_pinn_inverse.py": sha(ROOT / "SciML/models/v12/learning_pinn_inverse.py"),
        },
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8", newline="\n")
    records: list[dict[str, object]] = []
    for scheme_name, coordinates in schemes.items():
        clean = exact_temperature(coordinates[:, 0], coordinates[:, 1], TRUE_DIFFUSIVITY)[:, None]
        for noise in NOISE_LEVELS:
            for seed in NOISE_SEEDS:
                rng = np.random.default_rng(seed)
                observed = clean + noise * rng.normal(size=clean.shape)
                model, training = fit(
                    coordinates,
                    observed,
                    seed=seed,
                    epochs=epochs,
                    initial_diffusivity=0.25,
                    physics=True,
                    lbfgs_steps=lbfgs_steps,
                )
                prediction = predict(model, grid)
                identified = float(model.diffusivity.detach())
                records.append({
                    "scheme": scheme_name,
                    "noise_sd": float(noise),
                    "seed": seed,
                    "observation_count": int(len(coordinates)),
                    "identified_diffusivity": identified,
                    "relative_parameter_error": abs(identified - TRUE_DIFFUSIVITY) / TRUE_DIFFUSIVITY,
                    "dense_field_rmse": float(np.sqrt(np.mean((prediction - truth) ** 2))),
                    "training": training,
                })
    grouped: dict[tuple[str, float], list[dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(record["scheme"], record["noise_sd"])].append(record)
    intervals = []
    for (scheme, noise), group in sorted(grouped.items()):
        intervals.append({
            "scheme": scheme,
            "noise_sd": noise,
            "seed_count": len(group),
            "identified_diffusivity_interval": _quantiles([r["identified_diffusivity"] for r in group]),
            "relative_parameter_error_interval": _quantiles([r["relative_parameter_error"] for r in group]),
            "dense_field_rmse_interval": _quantiles([r["dense_field_rmse"] for r in group]),
        })
    summary = {
        "status": "completed_wp5_descriptive_identifiability_interval",
        "manufactured_not_SMA": True,
        "record_count": len(records),
        "interval_count": len(intervals),
        "records": records,
        "intervals": intervals,
        "fresh_training_calls": len(records),
        "fresh_solver_calls": 0,
        "elapsed_seconds": time.monotonic() - started,
        "interpretation": "Empirical optimizer-and-noise spread for a manufactured equation. These intervals are descriptive, not statistical confidence intervals and do not establish SMA parameter identifiability.",
    }
    (output / "records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8", newline="\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lbfgs-steps", type=int, default=25)
    args = parser.parse_args()
    report = run(args.output, epochs=args.epochs, lbfgs_steps=args.lbfgs_steps)
    print(json.dumps({
        "status": report["status"],
        "record_count": report["record_count"],
        "interval_count": report["interval_count"],
        "elapsed_seconds": report["elapsed_seconds"],
        "fresh_solver_calls": report["fresh_solver_calls"],
    }, indent=2))


if __name__ == "__main__":
    main()

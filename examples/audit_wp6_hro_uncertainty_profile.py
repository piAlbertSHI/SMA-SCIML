"""Decompose c3s4 HTF ensemble coverage by time and radius."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import data
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hro_ensemble import HROEnsemble


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp6_hro_uncertainty_profile_20261126_r1"
SEEDS = (20261121, 20261122, 20261123)
CANDIDATE = "fluid_separated_balanced"
TIME_EDGES = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])
RADIUS_EDGES = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])


def _bin_metrics(error: np.ndarray, spread: np.ndarray, coordinates: np.ndarray, edges: np.ndarray, axis: int) -> list[dict[str, object]]:
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        selected = np.flatnonzero((coordinates >= left) & (coordinates < right))
        error_slice = np.take(error, selected, axis=axis)
        spread_slice = np.take(spread, selected, axis=axis)
        rows.append({
            "left": float(left),
            "right": float(min(right, 1.0)),
            "rmse_K": float(np.sqrt(np.mean(np.square(error_slice)))),
            "mean_spread_K": float(np.mean(spread_slice)),
            "two_sigma_coverage": float(np.mean(np.abs(error_slice) <= 2.0 * spread_slice)),
            "undercoverage_fraction": float(np.mean(np.abs(error_slice) > 2.0 * spread_slice)),
        })
    return rows


def _case_profile(ensemble: HROEnsemble, d: dict[str, np.ndarray], case_index: int) -> dict[str, object]:
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    with torch.no_grad():
        output = ensemble(
            torch.tensor(d["initial"][case_index:case_index + 1]),
            torch.tensor(d["control"][case_index:case_index + 1]),
            int(d["cycles"][case_index]),
            times=times,
            positions=positions,
        )
    field_position = next(i for i, key in enumerate(output["field_keys"]) if tuple(key) == (3, 4))
    predicted = output["fields"][0, field_position, 1].cpu().numpy()[1:]
    spread = output["fields_std"][0, field_position, 1].cpu().numpy()[1:]
    field_rows = np.flatnonzero(
        (d["field_case_index"] == case_index) &
        (d["field_cycle"] == 3) &
        (d["field_stage"] == 4)
    )
    if len(field_rows) != 1:
        raise ValueError("Expected one c3s4 field truth row")
    truth = d["field_truth"][field_rows[0], 1, 1:]
    error = predicted - truth
    time = np.linspace(0.0, 1.0, error.shape[0])
    radius = np.linspace(0.0, 1.0, error.shape[1])
    return {
        "case_id": str(d["case_ids"][case_index]),
        "material": "recAS" if "_recas_" in str(d["case_ids"][case_index]).lower() else "recA",
        "overall": {
            "rmse_K": float(np.sqrt(np.mean(np.square(error)))),
            "mean_spread_K": float(np.mean(spread)),
            "two_sigma_coverage": float(np.mean(np.abs(error) <= 2.0 * spread)),
            "undercoverage_fraction": float(np.mean(np.abs(error) > 2.0 * spread)),
            "peak_error_time_fraction": float(time[int(np.argmax(np.sqrt(np.mean(np.square(error), axis=1))))]),
            "peak_error_radius_fraction": float(radius[int(np.argmax(np.sqrt(np.mean(np.square(error), axis=0))))]),
        },
        "time_bins": _bin_metrics(error, spread, time, TIME_EDGES, axis=0),
        "radius_bins": _bin_metrics(error, spread, radius, RADIUS_EDGES, axis=1),
    }


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new WP6 uncertainty profile directory")
    d, provenance = data()
    fixed_test = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    paths = [source / CANDIDATE / f"s{seed}" / "model.pt" for seed in SEEDS]
    if len(fixed_test) != 2 or not all(path.is_file() for path in paths):
        raise ValueError("Expected two fixed c3s4 cases and three ensemble checkpoints")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_wp6_hro_uncertainty_profile",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_summary_sha256": sha(source / "summary.json"),
        "checkpoint_sha256": {str(seed): sha(path) for seed, path in zip(SEEDS, paths)},
        "candidate": CANDIDATE,
        "seeds": list(SEEDS),
        "fixed_three_cycle_case_ids": d["case_ids"][fixed_test].tolist(),
        "state_snapshot_sha256": provenance["snapshot_sha256"],
        "selection_boundary": "The fluid-separated ensemble was selected before this coverage profile.",
        "metric": "HTF channel of c3s4, excluding time zero, two-sigma empirical coverage",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        ensemble = HROEnsemble.load(paths)
        rows = [_case_profile(ensemble, d, int(index)) for index in fixed_test]
    report = {
        "status": "completed_wp6_hro_uncertainty_profile",
        "selection_boundary": protocol["selection_boundary"],
        "rows": rows,
        "acceptance": {
            "independent_calibration_established": False,
            "engineering_acceptance_allowed": False,
            "interpretation": "The profile locates historical time-radius undercoverage and is not an independent uncertainty guarantee.",
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "artifacts": {path.relative_to(output).as_posix(): sha(path) for path in sorted(output.rglob("*")) if path.is_file() and path.name != "summary.json"},
    }
    write(output / "summary.json", report)
    return {
        "status": report["status"],
        "case_count": len(rows),
        "materials": [row["material"] for row in rows],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    d, provenance = data()
    if provenance["snapshot_sha256"] != protocol["state_snapshot_sha256"]:
        raise ValueError("State snapshot changed")
    source = ROOT / protocol["source"]
    paths = [source / CANDIDATE / f"s{seed}" / "model.pt" for seed in protocol["seeds"]]
    if sha(source / "summary.json") != protocol["source_summary_sha256"]:
        raise ValueError("Ensemble summary changed")
    if {str(seed): sha(path) for seed, path in zip(protocol["seeds"], paths)} != protocol["checkpoint_sha256"]:
        raise ValueError("Ensemble checkpoint changed")
    fixed_test = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        rows = [_case_profile(HROEnsemble.load(paths), d, int(index)) for index in fixed_test]
    if rows != summary["rows"]:
        raise ValueError("WP6 uncertainty profile replay mismatch")
    return {"status": "verified_wp6_hro_uncertainty_profile", "case_count": len(rows), "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

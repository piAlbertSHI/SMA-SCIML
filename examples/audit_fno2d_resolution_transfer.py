"""Audit FNO2D resolution behavior using only the archived field snapshot.

The audit reloads the three saved observed-entry checkpoints and evaluates them
on 51-, 101- and 201-point *uniform* spatial grids.  Entry fields and labels
are linearly interpolated from the recorded 101-point grid.  This is an
inference-only numerical-resolution diagnostic.  It does not provide an
independent mesh truth or a grid-generalization claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .train_fno2d_existing import prepare, rmse
from SciML.models.operators.fno2d import FNO2DConfig, SpaceTimeFNO2d


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_resolution_transfer_20261127_r1"
SEEDS = (20261121, 20261122, 20261123)
GRID_POINTS = (51, 101, 201)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _interpolate_spatial(values: np.ndarray, positions: np.ndarray) -> np.ndarray:
    source = np.linspace(0.0, 1.0, values.shape[-1])
    flat = values.reshape(-1, values.shape[-1])
    interpolated = np.stack(
        [np.interp(positions, source, row) for row in flat],
        axis=0,
    )
    return interpolated.reshape(values.shape[:-1] + (len(positions),))


def _load_checkpoint(path: Path) -> SpaceTimeFNO2d:
    payload = torch.load(path, weights_only=True)
    config = FNO2DConfig(**payload["config"])
    model = SpaceTimeFNO2d(config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _one_grid(
    model: SpaceTimeFNO2d,
    arrays: dict[str, object],
    conditions: torch.Tensor,
    grid_points: int,
) -> dict[str, float | int]:
    positions_np = np.linspace(0.0, 1.0, grid_points)
    initial_np = _interpolate_spatial(np.asarray(arrays["test_initial"]), positions_np)
    truth_np = _interpolate_spatial(np.asarray(arrays["test_fields"]), positions_np)
    initial = torch.from_numpy(initial_np)
    truth = torch.from_numpy(truth_np)
    times = torch.linspace(0.0, 1.0, truth.shape[2], dtype=torch.float64)
    positions = torch.from_numpy(positions_np)
    with torch.no_grad():
        prediction = model(initial, conditions, times=times, positions=positions)
    future_prediction = prediction[:, :, 1:, :]
    future_truth = truth[:, :, 1:, :]
    persistence = initial[:, :, None, :].expand_as(future_truth)
    return {
        "grid_points": grid_points,
        "full_field_rmse_K": rmse(prediction, truth),
        "full_persistence_rmse_K": rmse(initial[:, :, None, :].expand_as(truth), truth),
        "full_sma_rmse_K": rmse(prediction[:, 0], truth[:, 0]),
        "full_htf_rmse_K": rmse(prediction[:, 1], truth[:, 1]),
        "field_rmse_K": rmse(future_prediction, future_truth),
        "persistence_rmse_K": rmse(persistence, future_truth),
        "sma_rmse_K": rmse(future_prediction[:, 0], future_truth[:, 0]),
        "htf_rmse_K": rmse(future_prediction[:, 1], future_truth[:, 1]),
        "sma_persistence_rmse_K": rmse(persistence[:, 0], future_truth[:, 0]),
        "htf_persistence_rmse_K": rmse(persistence[:, 1], future_truth[:, 1]),
        "entry_max_abs_error_K": float(torch.max(torch.abs(prediction[:, :, 0] - initial))),
        "finite_prediction": bool(torch.isfinite(prediction).all()),
    }


def _build_report(
    checkpoints: tuple[Path, ...] = tuple(
        ROOT / f"evidence/local_studies/fno2d_confirmation_20261124/s{seed}/model.pt"
        for seed in SEEDS
    ),
    grid_points: tuple[int, ...] = GRID_POINTS,
) -> dict[str, object]:
    if len(checkpoints) != len(SEEDS):
        raise ValueError("the resolution audit requires the three confirmation checkpoints")
    if any(points < 2 for points in grid_points):
        raise ValueError("each grid must contain at least two points")
    if tuple(sorted(set(grid_points))) != grid_points:
        raise ValueError("grid points must be unique and sorted")
    arrays = prepare()
    train_conditions = np.asarray(arrays["train_conditions"])
    test_conditions = np.asarray(arrays["test_conditions"])
    condition_scale = np.where(train_conditions.std(axis=0) > 0.0, train_conditions.std(axis=0), 1.0)
    conditions = torch.from_numpy((test_conditions - train_conditions.mean(axis=0)) / condition_scale)
    seed_reports: dict[str, object] = {}
    source_hashes: dict[str, str] = {
        "data/historical12_training_fields.npz": _sha(ROOT / "data/historical12_training_fields.npz"),
        "data/historical12_state.npz": _sha(ROOT / "data/historical12_state.npz"),
    }
    for seed, checkpoint in zip(SEEDS, checkpoints):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        source_hashes[checkpoint.relative_to(ROOT).as_posix()] = _sha(checkpoint)
        torch.set_num_threads(1)
        model = _load_checkpoint(checkpoint)
        rows = [_one_grid(model, arrays, conditions, points) for points in grid_points]
        seed_reports[str(seed)] = {
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "grid_rows": rows,
        }

    aggregate: dict[str, object] = {}
    metric_names = (
        "full_field_rmse_K",
        "full_persistence_rmse_K",
        "full_sma_rmse_K",
        "full_htf_rmse_K",
        "field_rmse_K",
        "persistence_rmse_K",
        "sma_rmse_K",
        "htf_rmse_K",
        "sma_persistence_rmse_K",
        "htf_persistence_rmse_K",
        "entry_max_abs_error_K",
    )
    for index, points in enumerate(grid_points):
        rows = [seed_reports[str(seed)]["grid_rows"][index] for seed in SEEDS]
        if len(rows) != len(SEEDS):
            raise ValueError("grid aggregation received an unexpected row count")
        aggregate[str(points)] = {
            metric: {
                "mean": float(np.mean([row[metric] for row in rows])),
                "sd": float(np.std([row[metric] for row in rows], ddof=1)),
                "values": [row[metric] for row in rows],
            }
            for metric in metric_names
        }

    baseline = aggregate[str(101)] if 101 in grid_points else None
    relative_to_101: dict[str, object] = {}
    if baseline is not None:
        for points in grid_points:
            relative_to_101[str(points)] = {
                metric: float(
                    aggregate[str(points)][metric]["mean"] / baseline[metric]["mean"] - 1.0
                )
                for metric in ("full_field_rmse_K", "field_rmse_K", "sma_rmse_K", "htf_rmse_K")
            }

    return {
        "status": "completed_fno2d_resolution_transfer_diagnostic",
        "model": "SpaceTimeFNO2d",
        "seeds": list(SEEDS),
        "grid_points": list(grid_points),
        "training_field_count": int(len(arrays["train_fields"])),
        "held_out_field_count": int(len(arrays["test_fields"])),
        "metric_definition": {
            "full": "all 50 recorded time points, including exact t=0 entry",
            "future": "49 points after the exact t=0 entry",
            "grid_truth": "linear interpolation of the recorded 101-point truth",
        },
        "aggregate": aggregate,
        "relative_to_101": relative_to_101,
        "source_sha256": source_hashes,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "independent_grid_truth": False,
        "historical_test_cohort_reused": True,
        "scope": (
            "Inference-only uniform-grid diagnostic. Entry fields and labels are linearly "
            "interpolated from the recorded 101-point grid. It does not establish "
            "mesh-independent transfer, unseen-material transfer or autonomous accuracy."
        ),
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output)
    if output.exists():
        raise FileExistsError("use a new FNO2D resolution-transfer directory")
    report = _build_report()
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "manifest.json").write_text(
        json.dumps({"sha256": {"summary.json": _sha(output / "summary.json")}}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output)
    summary_path = output / "summary.json"
    manifest_path = output / "manifest.json"
    if not summary_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(output)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("sha256", {}).get("summary.json") != _sha(summary_path):
        raise ValueError("FNO2D resolution summary hash mismatch")
    if summary.get("status") != "completed_fno2d_resolution_transfer_diagnostic":
        raise ValueError("unexpected FNO2D resolution status")
    if summary.get("fresh_training_calls") != 0 or summary.get("fresh_solver_calls") != 0:
        raise ValueError("resolution audit must be read-only")
    if summary.get("grid_points") != list(GRID_POINTS):
        raise ValueError("unexpected resolution grid list")
    if not summary.get("independent_grid_truth") is False:
        raise ValueError("resolution audit must retain its interpolation boundary")
    for row in summary["aggregate"].values():
        if any(not np.isfinite(metric["mean"]) for metric in row.values()):
            raise ValueError("non-finite aggregate metric")
    return {
        "status": "verified_fno2d_resolution_transfer_diagnostic",
        "grid_points": summary["grid_points"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

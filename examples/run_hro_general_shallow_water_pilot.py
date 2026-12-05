"""Run a bounded shared-comparator pilot on PDEBench radial dam-break data.

The pilot uses one fixed contiguous case window and the same point queries,
normalization, split, and update budget for HRO-General, FNO, DeepONet, and a
graph neural operator.  It is an implementation/cost check for the frozen
cross-PDE protocol, not a final benchmark or a claim of generalization.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pdebench_http_range import HTTPRangeFile
from run_hro_general_darcy_pilot import Predictor, graph_edges, mesh_coordinates, write_json
from SciML.models.operators.general_baselines import (
    GraphNeuralOperator,
    PointDeepONet,
    PointOperatorConfig,
    RegularGridFNO,
    RegularGridPointAdapter,
)
from SciML.models.operators.hro_general import (
    HROGeneralOperator,
    make_hro_general_config,
)


FILE_ID = 133021
FILE_SIZE = 6_626_098_972
FILE_MD5 = "75d838c47aa410694bdc912ea7f22282"
SEED = 20261206
CASE_START = 30
CASE_COUNT = 64
GRID_STEP = 4
TIME_INDICES = np.arange(10, 101, 10, dtype=np.int64)
UPDATES = 200
BATCH_SIZE = 4
HRO_VARIANT = os.environ.get("HRO_GENERAL_VARIANT", "control")


def screen_hro_config():
    return make_hro_general_config(
        spatial_dim=2,
        input_channels=1,
        output_channels=1,
        variant=HRO_VARIANT,
        transient=True,
    )


def make_run_directory() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / ".batch_runtime" / "hro_general_operator_20261204" / (
        f"shallow_water_{HRO_VARIANT}_{stamp}"
    )
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_subset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    saved_source = os.environ.get("HRO_GENERAL_DATA_SOURCE_DIR")
    if saved_source:
        source_dir = Path(saved_source).resolve()
        arrays_path = source_dir / "selected_data_and_predictions.npz"
        selection_path = source_dir / "data_selection.json"
        if not arrays_path.is_file() or not selection_path.is_file():
            raise FileNotFoundError(
                "offline shallow-water source needs selected_data_and_predictions.npz "
                "and data_selection.json"
            )
        with np.load(arrays_path, allow_pickle=False) as arrays:
            initial = np.asarray(arrays["input_initial_fields"], dtype=np.float32)
            future = np.asarray(arrays["target_transient_fields"], dtype=np.float32)
            query_coordinates = np.asarray(arrays["query_coordinates"], dtype=np.float32)
            case_ids = np.asarray(arrays["selected_case_ids"], dtype=np.int64)
        data_info = json.loads(selection_path.read_text(encoding="utf-8"))
        if initial.shape != (CASE_COUNT, 32, 32, 1):
            raise ValueError(f"offline source initial-field shape is invalid: {initial.shape}")
        if future.shape != (CASE_COUNT, len(TIME_INDICES), 32, 32, 1):
            raise ValueError(f"offline source target-field shape is invalid: {future.shape}")
        if query_coordinates.shape != (32 * 32, 2):
            raise ValueError(f"offline source query-coordinate shape is invalid: {query_coordinates.shape}")
        if case_ids.tolist() != data_info.get("selected_case_ids"):
            raise ValueError("offline source case IDs do not match the saved selection record")
        x_axis = np.unique(query_coordinates[:, 0])
        y_axis = np.unique(query_coordinates[:, 1])
        if len(x_axis) != 32 or len(y_axis) != 32:
            raise ValueError("offline source query grid is not the expected 32x32 grid")
        if not (np.isfinite(initial).all() and np.isfinite(future).all()):
            raise ValueError("offline source fields contain non-finite values")
        data_info = dict(data_info)
        data_info["selected_case_ids"] = case_ids.tolist()
        data_info["range_bytes_fetched"] = 0
        data_info["range_transfer_seconds"] = 0.0
        data_info["source_reused_from_run"] = str(source_dir)
        data_info["source_read_mode"] = "existing local selected fields; no PDEBench download"
        return initial, future, x_axis, y_axis, data_info

    case_ids = np.arange(CASE_START, CASE_START + CASE_COUNT, dtype=np.int64)
    remote = HTTPRangeFile(
        FILE_ID,
        block_size=4 * 1024 * 1024,
        cache_blocks=16,
        # The shallow-water shard stores per-case transient arrays in larger
        # HDF5 chunks than the Darcy/diffusion pilots.  This is a deliberate
        # bounded allowance for the fixed 64-case window, not a full download.
        max_fetch_bytes=768 * 1024 * 1024,
        timeout=45.0,
    )
    started = time.perf_counter()
    rows = []
    x_axis = y_axis = t_axis = None
    with h5py.File(remote, "r") as dataset:
        for case_id in case_ids:
            key = f"{int(case_id):04d}"
            if key not in dataset:
                raise KeyError(f"selected shallow-water dataset is missing group {key}")
            group = dataset[key]
            if "data" not in group or "grid" not in group:
                raise KeyError(f"selected shallow-water case {key} has no data/grid groups")
            field = group["data"]
            if field.shape != (101, 128, 128, 1):
                raise ValueError(f"unexpected shallow-water shape for case {key}: {field.shape}")
            if x_axis is None:
                x_axis = np.asarray(group["grid"]["x"][:], dtype=np.float32)
                y_axis = np.asarray(group["grid"]["y"][:], dtype=np.float32)
                t_axis = np.asarray(group["grid"]["t"][:], dtype=np.float32)
                if x_axis.shape != (128,) or y_axis.shape != (128,) or t_axis.shape != (101,):
                    raise ValueError("unexpected shallow-water coordinate-grid shapes")
            initial = np.asarray(field[0, ::GRID_STEP, ::GRID_STEP, :], dtype=np.float32)
            future = np.asarray(
                field[TIME_INDICES, ::GRID_STEP, ::GRID_STEP, :], dtype=np.float32
            )
            rows.append((initial, future))
    if remote.size != FILE_SIZE:
        raise ValueError(f"PDEBench file size changed: expected {FILE_SIZE}, got {remote.size}")
    initial = np.stack([row[0] for row in rows])
    future = np.stack([row[1] for row in rows])
    x_used = x_axis[::GRID_STEP]
    y_used = y_axis[::GRID_STEP]
    if not (np.isfinite(initial).all() and np.isfinite(future).all()):
        raise ValueError("selected shallow-water cases contain non-finite values")
    if np.any(np.diff(x_used) <= 0) or np.any(np.diff(y_used) <= 0):
        raise ValueError("shallow-water coordinate axes must be strictly increasing")
    data_info = {
        "file_id": FILE_ID,
        "file_name": "2D_rdb_NA_NA.h5",
        "file_size_bytes": FILE_SIZE,
        "file_md5_from_dataverse_catalog": FILE_MD5,
        "source_case_count": "not expanded during bounded pilot",
        "case_selection_method": "fixed contiguous case window for reproducible cost pilot",
        "selected_case_window": [CASE_START, CASE_START + CASE_COUNT - 1],
        "selected_case_ids": case_ids.tolist(),
        "split_case_ids": {},
        "source_field_shape": [101, 128, 128, 1],
        "used_initial_shape": list(initial.shape[1:]),
        "used_target_shape": list(future.shape[1:]),
        "selected_time_indices": TIME_INDICES.tolist(),
        "normalized_query_times": (TIME_INDICES / 100.0).tolist(),
        "spatial_subsample_step": GRID_STEP,
        "x_axis_used": x_used.tolist(),
        "y_axis_used": y_used.tolist(),
        "source_time_bounds": [float(t_axis.min()), float(t_axis.max())],
        "range_bytes_fetched": int(remote.bytes_fetched),
        "range_read_budget_bytes": 768 * 1024 * 1024,
        "range_transfer_seconds": round(time.perf_counter() - started, 3),
        "coordinate_rule": "native PDEBench x/y axes after uniform stride-4 sampling",
    }
    return initial, future, x_used, y_used, data_info


def make_models(coordinates: torch.Tensor, bounds: tuple[tuple[float, float], ...]):
    config = PointOperatorConfig(
        spatial_dim=2,
        input_channels=1,
        output_channels=1,
        width=16,
        rank=24,
        fourier_bands=4,
        graph_layers=2,
        nearest_nodes=8,
    )
    torch.manual_seed(SEED + 101)
    hro_config = screen_hro_config()
    hro_model = HROGeneralOperator(hro_config)
    edges = graph_edges(coordinates)
    adapter = RegularGridPointAdapter((32, 32), bounds, neighbors=8, power=2.0)
    torch.manual_seed(SEED + 102)
    fno_model = RegularGridFNO(
        spatial_dim=2,
        input_channels=1,
        output_channels=1,
        width=16,
        modes=8,
        layers=3,
        fourier_bands=4,
    )
    torch.manual_seed(SEED + 103)
    deeponet_model = PointDeepONet(config)
    torch.manual_seed(SEED + 104)
    graph_model = GraphNeuralOperator(config)
    return [
        Predictor("HRO-General", hro_model, edges=edges),
        Predictor(
            "FNO",
            fno_model,
            adapter=adapter,
        ),
        Predictor("DeepONet", deeponet_model),
        Predictor("Graph operator", graph_model, edges=edges),
    ]


def predict_group(
    predictor: Predictor,
    coordinates: torch.Tensor,
    inputs: torch.Tensor,
    times: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return predictor(
        coordinates,
        inputs.index_select(0, indices),
        times.expand(len(indices), -1),
    )


def evaluate(
    predictor: Predictor,
    coordinates: torch.Tensor,
    inputs: torch.Tensor,
    targets_native: torch.Tensor,
    times: torch.Tensor,
    target_mean: torch.Tensor,
    target_scale: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[dict, np.ndarray]:
    predictor.model.eval()
    relative_cases = []
    rmse_cases = []
    relative_by_time = [[] for _ in range(targets_native.shape[1])]
    predictions = []
    with torch.no_grad():
        for start in range(0, len(indices), BATCH_SIZE):
            group = indices[start : start + BATCH_SIZE]
            normalized = predict_group(predictor, coordinates, inputs, times, group)
            prediction = normalized * target_scale + target_mean
            truth = targets_native.index_select(0, group)
            difference = prediction - truth
            axes = (1, 2, 3)
            relative = torch.linalg.vector_norm(difference, dim=axes) / torch.linalg.vector_norm(
                truth, dim=axes
            ).clamp_min(1e-12)
            rmse = torch.sqrt(torch.mean(difference.square(), dim=axes))
            relative_cases.extend(relative.tolist())
            rmse_cases.extend(rmse.tolist())
            for time_index in range(truth.shape[1]):
                delta = difference[:, time_index]
                field = truth[:, time_index]
                local_relative = torch.linalg.vector_norm(delta, dim=(1, 2)) / torch.linalg.vector_norm(
                    field, dim=(1, 2)
                ).clamp_min(1e-12)
                relative_by_time[time_index].extend(local_relative.tolist())
            predictions.append(prediction.cpu().numpy())
    predictor.model.train()
    return (
        {
            "relative_l2_mean": float(np.mean(relative_cases)),
            "relative_l2_std_cases": float(np.std(relative_cases, ddof=1)),
            "rmse_native_mean": float(np.mean(rmse_cases)),
            "rmse_native_std_cases": float(np.std(rmse_cases, ddof=1)),
            "test_case_count": len(indices),
            "time_resolved_relative_l2_mean": [
                float(np.mean(values)) for values in relative_by_time
            ],
        },
        np.concatenate(predictions, axis=0),
    )


def fit(
    predictor: Predictor,
    coordinates: torch.Tensor,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    times: torch.Tensor,
    train_indices: torch.Tensor,
    validation_indices: torch.Tensor,
    run_dir: Path,
) -> dict:
    torch.manual_seed(SEED)
    predictor.model.train()
    optimizer = torch.optim.Adam(predictor.model.parameters(), lr=1e-3)
    rng = np.random.default_rng(SEED)
    batch_size = min(BATCH_SIZE, len(train_indices))
    best_loss = math.inf
    best_update = 0
    best_state = None
    started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        sampled = rng.choice(train_indices.numpy(), size=batch_size, replace=True)
        indices = torch.as_tensor(sampled, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        prediction = predict_group(predictor, coordinates, inputs, times, indices)
        target = targets.index_select(0, indices)
        loss = torch.mean((prediction - target).square())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{predictor.name} produced a non-finite training loss")
        loss.backward()
        optimizer.step()
        if update % 20 == 0 or update == UPDATES:
            predictor.model.eval()
            with torch.no_grad():
                validation_prediction = predict_group(
                    predictor, coordinates, inputs, times, validation_indices
                )
                validation_loss = torch.mean(
                    (validation_prediction - targets.index_select(0, validation_indices)).square()
                ).item()
            predictor.model.train()
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_update = update
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in predictor.model.state_dict().items()
                }
    if best_state is None:
        raise RuntimeError(f"{predictor.name} produced no finite validation checkpoint")
    predictor.model.load_state_dict(best_state)
    checkpoint = run_dir / f"{predictor.name.lower().replace(' ', '_').replace('-', '_')}.pt"
    torch.save(best_state, checkpoint)
    return {
        "updates": UPDATES,
        "best_update": best_update,
        "best_validation_mse_standardized": best_loss,
        "training_seconds": round(time.perf_counter() - started, 3),
        "parameters": sum(parameter.numel() for parameter in predictor.model.parameters()),
        "checkpoint": checkpoint.name,
    }


def run() -> dict:
    torch.set_num_threads(1)
    np.random.seed(SEED)
    run_dir = make_run_directory()
    protocol = {
        "objective": "One-seed transient-task pipeline and CPU-cost pilot; not a final benchmark result.",
        "task": "PDEBench 2D radial dam-break shallow-water",
        "methods": ["HRO-General", "FNO", "DeepONet", "Graph operator"],
        "hro_variant": HRO_VARIANT,
        "same_case_ids_split_and_query_points_for_all_methods": True,
        "seed": SEED,
        "sample_count": CASE_COUNT,
        "case_window": [CASE_START, CASE_START + CASE_COUNT - 1],
        "split": "70/10/20 condition-level over a fixed contiguous 64-case window",
        "updates_per_method": UPDATES,
        "batch_size": BATCH_SIZE,
        "spatial_subsample_step": GRID_STEP,
        "target_time_indices": TIME_INDICES.tolist(),
        "range_read_budget_bytes": 768 * 1024 * 1024,
        "normalization": "global input/output mean and standard deviation fit on training cases only",
        "physical_solver_calls": 0,
        "full_dataset_download": False,
        "arxiv_edits": 0,
        "github_pushes": 0,
    }
    write_json(run_dir / "protocol.json", protocol)
    try:
        initial, future, x_axis, y_axis, data_info = load_subset()
        split_rng = np.random.default_rng(SEED + 1)
        permutation = split_rng.permutation(CASE_COUNT)
        train_count = round(CASE_COUNT * 0.70)
        validation_count = round(CASE_COUNT * 0.10)
        train_indices = torch.from_numpy(permutation[:train_count].copy()).long()
        validation_indices = torch.from_numpy(
            permutation[train_count : train_count + validation_count].copy()
        ).long()
        test_indices = torch.from_numpy(
            permutation[train_count + validation_count :].copy()
        ).long()
        selected = data_info["selected_case_ids"]
        data_info["split_case_ids"] = {
            "train": [int(selected[index]) for index in train_indices],
            "validation": [int(selected[index]) for index in validation_indices],
            "test": [int(selected[index]) for index in test_indices],
        }
        write_json(run_dir / "data_selection.json", data_info)

        coordinates = mesh_coordinates(x_axis, y_axis)
        bounds = ((float(x_axis.min()), float(x_axis.max())),
                  (float(y_axis.min()), float(y_axis.max())))
        initial_native = torch.from_numpy(initial.reshape(CASE_COUNT, -1, 1).copy())
        targets_native = torch.from_numpy(future.reshape(CASE_COUNT, len(TIME_INDICES), -1, 1).copy())
        input_mean = initial_native.index_select(0, train_indices).mean()
        input_scale = initial_native.index_select(0, train_indices).std().clamp_min(1e-8)
        target_mean = targets_native.index_select(0, train_indices).mean()
        target_scale = targets_native.index_select(0, train_indices).std().clamp_min(1e-8)
        inputs = (initial_native - input_mean) / input_scale
        targets = (targets_native - target_mean) / target_scale
        times = torch.from_numpy((TIME_INDICES / 100.0).astype(np.float32))

        torch.manual_seed(SEED)
        predictors = make_models(coordinates, bounds)
        if HRO_VARIANT == "capacity_transient_residual":
            for predictor in predictors:
                if predictor.name == "HRO-General":
                    predictor.residual_baseline = lambda values, x_scale=input_scale, x_mean=input_mean, y_mean=target_mean, y_scale=target_scale: (
                        values * x_scale + x_mean - y_mean
                    ) / y_scale
        results = {
            "protocol": protocol,
            "data": data_info,
            "normalizers": {
                "input_mean": float(input_mean),
                "input_std": float(input_scale),
                "target_mean": float(target_mean),
                "target_std": float(target_scale),
                "fit_on": "training cases only",
            },
            "models": {},
        }
        predictions = {
            "selected_case_ids": np.asarray(selected, dtype=np.int64),
            "test_case_ids": np.asarray(data_info["split_case_ids"]["test"], dtype=np.int64),
            "query_times": times.numpy(),
            "query_coordinates": coordinates.numpy(),
            "input_initial_fields": initial,
            "target_transient_fields": future,
        }
        replay_checks = {}
        for predictor in predictors:
            training = fit(
                predictor,
                coordinates,
                inputs,
                targets,
                times,
                train_indices,
                validation_indices,
                run_dir,
            )
            checkpoint_path = run_dir / training["checkpoint"]
            loaded_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            predictor.model.load_state_dict(loaded_state, strict=True)
            testing, prediction = evaluate(
                predictor,
                coordinates,
                inputs,
                targets_native,
                times,
                target_mean,
                target_scale,
                test_indices,
            )
            repeated_metrics, repeated_prediction = evaluate(
                predictor,
                coordinates,
                inputs,
                targets_native,
                times,
                target_mean,
                target_scale,
                test_indices,
            )
            metric_delta = max(
                abs(testing[key] - repeated_metrics[key])
                for key in (
                    "relative_l2_mean",
                    "relative_l2_std_cases",
                    "rmse_native_mean",
                    "rmse_native_std_cases",
                )
            )
            replay_checks[predictor.name] = {
                "checkpoint_loaded_strictly": True,
                "repeated_metric_max_absolute_delta": float(metric_delta),
                "metrics_replay_passed": bool(metric_delta <= 1e-7),
            }
            prediction_key = predictor.name.lower().replace(" ", "_").replace("-", "_")
            predictions[prediction_key] = prediction
            if not np.array_equal(prediction, repeated_prediction):
                raise RuntimeError(f"{predictor.name} checkpoint replay changed test predictions")
            results["models"][predictor.name] = {**training, **testing}
            write_json(run_dir / "results.json", results)

        np.savez_compressed(run_dir / "selected_data_and_predictions.npz", **predictions)
        replay = {
            "status": "passed" if all(item["metrics_replay_passed"] for item in replay_checks.values()) else "failed",
            "models": replay_checks,
            "prediction_arrays_saved": True,
            "physical_solver_calls": 0,
        }
        write_json(run_dir / "replay_check.json", replay)
        results["interpretation_boundary"] = (
            "Single-seed, fixed-window pilot. It verifies the transient 2D shared-model path and costs; "
            "it does not replace the planned three-seed matrix, full-range sampling, or unseen-geometry testing."
        )
        write_json(run_dir / "results.json", results)
        return {
            "status": "completed",
            "run_directory": str(run_dir),
            "sample_window": [CASE_START, CASE_START + CASE_COUNT - 1],
            "case_counts": {
                "train": len(train_indices),
                "validation": len(validation_indices),
                "test": len(test_indices),
            },
            "range_bytes_fetched": data_info["range_bytes_fetched"],
            "transfer_seconds": data_info["range_transfer_seconds"],
            "training_seconds_total": round(
                sum(item["training_seconds"] for item in results["models"].values()), 3
            ),
            "checkpoint_replay": replay["status"],
            "models": {
                name: {
                    "relative_l2_mean": item["relative_l2_mean"],
                    "training_seconds": item["training_seconds"],
                }
                for name, item in results["models"].items()
            },
            "full_dataset_download": False,
            "physical_solver_calls": 0,
        }
    except Exception as exc:
        write_json(
            run_dir / "failure.json",
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "note": "Failure evidence retained; diagnose before any new data read.",
            },
        )
        raise


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))

"""Run a bounded, one-seed HRO/PDEBench Darcy pipeline and cost pilot.

This reads a deterministic subset from the official PDEBench DaRUS HDF5 file
using HTTP byte ranges. It never writes the source dataset. Results and four
small checkpoints are kept in a unique local .batch_runtime run bundle.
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


FILE_ID = 133219
FILE_SIZE = 1_310_724_488
FILE_MD5 = "81694ed31306ff2e5f6b76349b0b4389"
SEED = 20261204
CASE_COUNT = 128
UPDATES = 200
BATCH_SIZE = 8
GRID_STEP = 4
HRO_VARIANT = os.environ.get("HRO_GENERAL_VARIANT", "control")


def screen_hro_config():
    return make_hro_general_config(
        spatial_dim=2,
        input_channels=1,
        output_channels=1,
        variant=HRO_VARIANT,
        transient=False,
    )


def make_run_directory() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = ROOT / ".batch_runtime" / "hro_general_operator_20261204" / (
        f"darcy_{HRO_VARIANT}_{stamp}"
    )
    base.mkdir(parents=True, exist_ok=False)
    return base


def write_json(path: Path, values: dict) -> None:
    path.write_text(json.dumps(values, indent=2, sort_keys=True), encoding="utf-8")


def load_darcy_subset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    saved_source = os.environ.get("HRO_GENERAL_DATA_SOURCE_DIR")
    if saved_source:
        source_dir = Path(saved_source).resolve()
        arrays_path = source_dir / "selected_data_and_predictions.npz"
        selection_path = source_dir / "data_selection.json"
        if not arrays_path.is_file() or not selection_path.is_file():
            raise FileNotFoundError(
                "offline Darcy source needs selected_data_and_predictions.npz "
                "and data_selection.json"
            )
        with np.load(arrays_path, allow_pickle=False) as arrays:
            coefficients = np.asarray(arrays["coefficients_32x32"], dtype=np.float32)
            pressure = np.asarray(arrays["pressure_32x32"], dtype=np.float32)
            query_coordinates = np.asarray(arrays["query_coordinates"], dtype=np.float32)
            case_ids = np.asarray(arrays["selected_case_ids"], dtype=np.int64)
        data_info = json.loads(selection_path.read_text(encoding="utf-8"))
        if coefficients.shape != (CASE_COUNT, 32, 32) or pressure.shape != coefficients.shape:
            raise ValueError("offline Darcy source fields do not match the 128-case 32x32 protocol")
        if query_coordinates.shape != (32 * 32, 2):
            raise ValueError(f"offline Darcy coordinates are invalid: {query_coordinates.shape}")
        if case_ids.tolist() != data_info.get("selected_case_ids"):
            raise ValueError("offline source case IDs do not match the saved selection record")
        x_axis = np.unique(query_coordinates[:, 0])
        y_axis = np.unique(query_coordinates[:, 1])
        if len(x_axis) != 32 or len(y_axis) != 32:
            raise ValueError("offline Darcy coordinates do not form the expected 32x32 grid")
        if not (np.isfinite(coefficients).all() and np.isfinite(pressure).all()):
            raise ValueError("offline Darcy fields contain non-finite values")
        data_info = dict(data_info)
        data_info["selected_case_ids"] = case_ids.tolist()
        data_info["range_bytes_fetched"] = 0
        data_info["range_transfer_seconds"] = 0.0
        data_info["source_reused_from_run"] = str(source_dir)
        data_info["source_read_mode"] = "existing local selected fields; no PDEBench download"
        return coefficients, pressure, x_axis, y_axis, data_info

    rng = np.random.default_rng(SEED)
    window_start = int(rng.integers(0, 10_000 - CASE_COUNT + 1))
    case_ids = np.arange(window_start, window_start + CASE_COUNT, dtype=np.int64)
    remote = HTTPRangeFile(
        FILE_ID,
        block_size=4 * 1024 * 1024,
        cache_blocks=4,
        max_fetch_bytes=64 * 1024 * 1024,
        timeout=30.0,
    )
    started = time.perf_counter()
    with h5py.File(remote, "r") as dataset:
        if int(dataset["nu"].shape[0]) != 10_000:
            raise ValueError("unexpected PDEBench Darcy sample count")
        if dataset["nu"].shape != (10_000, 128, 128):
            raise ValueError(f"unexpected nu shape: {dataset['nu'].shape}")
        if dataset["tensor"].shape != (10_000, 1, 128, 128):
            raise ValueError(f"unexpected tensor shape: {dataset['tensor'].shape}")
        case_slice = slice(window_start, window_start + CASE_COUNT)
        coefficients = np.asarray(dataset["nu"][case_slice], dtype=np.float32)
        pressure = np.asarray(dataset["tensor"][case_slice, 0], dtype=np.float32)
        x_axis = np.asarray(dataset["x-coordinate"][:], dtype=np.float32)
        y_axis = np.asarray(dataset["y-coordinate"][:], dtype=np.float32)
    range_bytes = remote.bytes_fetched
    if remote.size != FILE_SIZE:
        raise ValueError(f"PDEBench file size changed: expected {FILE_SIZE}, got {remote.size}")
    if not (np.isfinite(coefficients).all() and np.isfinite(pressure).all()):
        raise ValueError("selected PDEBench cases contain non-finite values")
    coefficients = coefficients[:, ::GRID_STEP, ::GRID_STEP]
    pressure = pressure[:, ::GRID_STEP, ::GRID_STEP]
    x_axis = x_axis[::GRID_STEP]
    y_axis = y_axis[::GRID_STEP]
    x_step = np.diff(x_axis)
    y_step = np.diff(y_axis)
    if (np.max(np.abs(x_step - x_step.mean())) > 1e-5 * (x_axis.max() - x_axis.min())
            or np.max(np.abs(y_step - y_step.mean())) > 1e-5 * (y_axis.max() - y_axis.min())):
        raise ValueError("the fixed FNO raster adapter requires uniformly spaced Darcy axes")
    data_info = {
        "file_id": FILE_ID,
        "file_name": "2D_DarcyFlow_beta1.0_Train.hdf5",
        "file_size_bytes": FILE_SIZE,
        "file_md5_from_dataverse_catalog": FILE_MD5,
        "source_case_count": 10_000,
        "case_selection_method": "seeded contiguous window; bounded pipeline/cost pilot only",
        "selected_case_window_start": window_start,
        "selected_case_ids": case_ids.tolist(),
        "grid_shape_original": [128, 128],
        "grid_shape_used": list(coefficients.shape[-2:]),
        "spatial_subsample_step": GRID_STEP,
        "range_bytes_fetched": int(range_bytes),
        "range_transfer_seconds": round(time.perf_counter() - started, 3),
        "x_bounds": [float(x_axis.min()), float(x_axis.max())],
        "y_bounds": [float(y_axis.min()), float(y_axis.max())],
        "x_uniform_max_deviation": float(np.max(np.abs(np.diff(x_axis) - np.diff(x_axis).mean()))),
        "y_uniform_max_deviation": float(np.max(np.abs(np.diff(y_axis) - np.diff(y_axis).mean()))),
    }
    return coefficients, pressure, x_axis, y_axis, data_info


def mesh_coordinates(x_axis: np.ndarray, y_axis: np.ndarray) -> torch.Tensor:
    y_grid, x_grid = np.meshgrid(y_axis, x_axis, indexing="ij")
    return torch.from_numpy(np.stack((x_grid, y_grid), axis=-1).reshape(-1, 2).copy())


def graph_edges(coordinates: torch.Tensor, neighbors: int = 8) -> torch.Tensor:
    distances = torch.cdist(coordinates, coordinates)
    distances.fill_diagonal_(torch.inf)
    nearest = distances.topk(min(neighbors, len(coordinates) - 1), largest=False).indices
    sources = torch.arange(len(coordinates)).unsqueeze(1).expand_as(nearest)
    return torch.stack((sources.reshape(-1), nearest.reshape(-1)))


class Predictor:
    def __init__(self, name: str, model: nn.Module, *, adapter=None, edges=None) -> None:
        self.name = name
        self.model = model
        self.adapter = adapter
        self.edges = edges
        self.residual_baseline = None

    def __call__(self, coordinates: torch.Tensor, values: torch.Tensor,
                 times: torch.Tensor) -> torch.Tensor:
        if self.name == "FNO":
            grid = self.adapter.rasterize(coordinates, values)
            field_grid = self.model(grid, times)
            return self.adapter.sample(field_grid, coordinates)
        if self.name == "HRO-General":
            prediction = self.model(
                coordinates, values, coordinates, times,
                edge_index=self.edges,
            )
            if self.residual_baseline is not None:
                prediction = prediction + self.residual_baseline(values).unsqueeze(1)
            return prediction
        if self.name == "Graph operator":
            return self.model(
                coordinates, values, coordinates, times,
                edge_index=self.edges,
            )
        return self.model(coordinates, values, coordinates, times)


def make_predictors(coordinates: torch.Tensor, bounds: tuple[tuple[float, float], ...]):
    edges = graph_edges(coordinates)
    point_config = PointOperatorConfig(
        spatial_dim=2, input_channels=1, output_channels=1,
        width=16, rank=24, fourier_bands=4, graph_layers=2, nearest_nodes=8,
    )
    torch.manual_seed(SEED + 101)
    hro_config = screen_hro_config()
    hro_model = HROGeneralOperator(hro_config)
    adapter = RegularGridPointAdapter(
        (32, 32), bounds, neighbors=8, power=2.0,
    )
    torch.manual_seed(SEED + 102)
    fno_model = RegularGridFNO(
        spatial_dim=2, input_channels=1, output_channels=1,
        width=16, modes=8, layers=3, fourier_bands=4,
    )
    torch.manual_seed(SEED + 103)
    deeponet_model = PointDeepONet(point_config)
    torch.manual_seed(SEED + 104)
    graph_model = GraphNeuralOperator(point_config)
    return [
        Predictor("HRO-General", hro_model, edges=edges),
        Predictor("FNO", fno_model, adapter=adapter),
        Predictor("DeepONet", deeponet_model),
        Predictor("Graph operator", graph_model, edges=edges),
    ]


def batch_prediction(
    predictor: Predictor,
    coordinates: torch.Tensor,
    inputs: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    batch_inputs = inputs.index_select(0, indices)
    query_times = torch.ones((len(indices), 1), dtype=inputs.dtype)
    return predictor(coordinates, batch_inputs, query_times)[:, 0]


def validation_loss(
    predictor: Predictor,
    coordinates: torch.Tensor,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    indices: torch.Tensor,
) -> float:
    predictor.model.eval()
    losses = []
    with torch.no_grad():
        for start in range(0, len(indices), BATCH_SIZE):
            group = indices[start:start + BATCH_SIZE]
            prediction = batch_prediction(predictor, coordinates, inputs, group)
            target = targets.index_select(0, group)
            losses.append(torch.mean((prediction - target) ** 2).item())
    predictor.model.train()
    return float(np.mean(losses))


def train_predictor(
    predictor: Predictor,
    coordinates: torch.Tensor,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    train_indices: torch.Tensor,
    validation_indices: torch.Tensor,
    run_dir: Path,
) -> dict:
    torch.manual_seed(SEED)
    predictor.model.train()
    optimizer = torch.optim.Adam(predictor.model.parameters(), lr=1e-3)
    rng = np.random.default_rng(SEED)
    best_loss = math.inf
    best_update = 0
    best_state = None
    start_time = time.perf_counter()
    batch_size = min(BATCH_SIZE, len(train_indices))

    for update in range(1, UPDATES + 1):
        sampled = rng.choice(train_indices.numpy(), size=batch_size, replace=True)
        indices = torch.as_tensor(sampled, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        prediction = batch_prediction(predictor, coordinates, inputs, indices)
        target = targets.index_select(0, indices)
        loss = torch.mean((prediction - target) ** 2)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{predictor.name} produced a non-finite training loss")
        loss.backward()
        optimizer.step()
        if update % 20 == 0 or update == UPDATES:
            score = validation_loss(
                predictor, coordinates, inputs, targets, validation_indices
            )
            if score < best_loss:
                best_loss = score
                best_update = update
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in predictor.model.state_dict().items()
                }

    if best_state is None:
        raise RuntimeError(f"{predictor.name} did not produce a validation checkpoint")
    predictor.model.load_state_dict(best_state)
    predictor.model.eval()
    checkpoint_path = run_dir / f"{predictor.name.lower().replace(' ', '_').replace('-', '_')}.pt"
    torch.save(best_state, checkpoint_path)
    return {
        "updates": UPDATES,
        "best_validation_mse_standardized": best_loss,
        "best_update": best_update,
        "training_seconds": round(time.perf_counter() - start_time, 3),
        "parameters": sum(parameter.numel() for parameter in predictor.model.parameters()),
        "checkpoint": checkpoint_path.name,
    }


def test_metrics(
    predictor: Predictor,
    coordinates: torch.Tensor,
    inputs: torch.Tensor,
    targets_native: torch.Tensor,
    target_mean: torch.Tensor,
    target_scale: torch.Tensor,
    indices: torch.Tensor,
) -> dict:
    predictor.model.eval()
    relative_errors = []
    rmse_values = []
    with torch.no_grad():
        for start in range(0, len(indices), BATCH_SIZE):
            group = indices[start:start + BATCH_SIZE]
            normalized = batch_prediction(predictor, coordinates, inputs, group)
            prediction = normalized * target_scale + target_mean
            truth = targets_native.index_select(0, group)
            difference = prediction - truth
            axes = tuple(range(1, difference.ndim))
            relative = torch.linalg.vector_norm(difference, dim=axes) / torch.linalg.vector_norm(
                truth, dim=axes
            ).clamp_min(1e-12)
            rmse = torch.sqrt(torch.mean(difference ** 2, dim=axes))
            relative_errors.extend(relative.tolist())
            rmse_values.extend(rmse.tolist())
    return {
        "relative_l2_mean": float(np.mean(relative_errors)),
        "relative_l2_std_cases": float(np.std(relative_errors, ddof=1)),
        "rmse_native_mean": float(np.mean(rmse_values)),
        "rmse_native_std_cases": float(np.std(rmse_values, ddof=1)),
        "test_case_count": len(indices),
    }


def run() -> dict:
    torch.set_num_threads(1)
    np.random.seed(SEED)
    run_dir = make_run_directory()
    protocol = {
        "objective": "One-seed pipeline and CPU-cost pilot; not a final benchmark result.",
        "task": "PDEBench 2D Darcy flow, beta=1.0",
        "methods": ["HRO-General", "FNO", "DeepONet", "Graph operator"],
        "hro_variant": HRO_VARIANT,
        "each_method_receives_same_cases_and_query_points": True,
        "seed": SEED,
        "sample_count": CASE_COUNT,
        "split": "70/10/20 condition-level over a seeded contiguous 128-case pilot window",
        "updates_per_method": UPDATES,
        "batch_size": BATCH_SIZE,
        "spatial_subsample_step": GRID_STEP,
        "normalization": "global input/output mean and standard deviation fit on training cases only",
        "physical_solver_calls": 0,
        "full_dataset_download": False,
        "arxiv_edits": 0,
        "github_pushes": 0,
    }
    write_json(run_dir / "protocol.json", protocol)
    try:
        coefficients, pressure, x_axis, y_axis, data_info = load_darcy_subset()
        split_rng = np.random.default_rng(SEED + 1)
        permutation = split_rng.permutation(CASE_COUNT)
        train_count = int(round(CASE_COUNT * 0.70))
        validation_count = int(round(CASE_COUNT * 0.10))
        train_indices = torch.from_numpy(permutation[:train_count].copy()).long()
        validation_indices = torch.from_numpy(
            permutation[train_count:train_count + validation_count].copy()
        ).long()
        test_indices = torch.from_numpy(
            permutation[train_count + validation_count:].copy()
        ).long()
        selected = data_info["selected_case_ids"]
        data_info["split_case_ids"] = {
            "train": [int(selected[index]) for index in train_indices],
            "validation": [int(selected[index]) for index in validation_indices],
            "test": [int(selected[index]) for index in test_indices],
        }
        write_json(run_dir / "data_selection.json", data_info)

        coordinates = mesh_coordinates(x_axis, y_axis)
        x_min, x_max = float(x_axis.min()), float(x_axis.max())
        y_min, y_max = float(y_axis.min()), float(y_axis.max())
        bounds = ((x_min, x_max), (y_min, y_max))
        input_native = torch.from_numpy(coefficients.reshape(CASE_COUNT, -1, 1).copy())
        target_native = torch.from_numpy(pressure.reshape(CASE_COUNT, -1, 1).copy())
        x_mean = input_native.index_select(0, train_indices).mean()
        x_scale = input_native.index_select(0, train_indices).std().clamp_min(1e-8)
        y_mean = target_native.index_select(0, train_indices).mean()
        y_scale = target_native.index_select(0, train_indices).std().clamp_min(1e-8)
        inputs = (input_native - x_mean) / x_scale
        targets = (target_native - y_mean) / y_scale

        torch.manual_seed(SEED)
        predictors = make_predictors(coordinates, bounds)
        results = {
            "protocol": protocol,
            "data": data_info,
            "normalizers": {
                "input_mean": float(x_mean), "input_std": float(x_scale),
                "target_mean": float(y_mean), "target_std": float(y_scale),
                "fit_on": "training cases only",
            },
            "models": {},
        }
        for predictor in predictors:
            training = train_predictor(
                predictor, coordinates, inputs, targets,
                train_indices, validation_indices, run_dir,
            )
            testing = test_metrics(
                predictor, coordinates, inputs, target_native, y_mean, y_scale, test_indices
            )
            results["models"][predictor.name] = {**training, **testing}
            write_json(run_dir / "results.json", results)

        results["interpretation_boundary"] = (
            "Single-seed bounded subset pilot only. It checks the common data/model/evaluation path "
            "and estimates cost; it is not sufficient for a model-ranking or generalization claim."
        )
        write_json(run_dir / "results.json", results)
        return {
            "status": "completed",
            "run_directory": str(run_dir),
            "range_bytes_fetched": data_info["range_bytes_fetched"],
            "transfer_seconds": data_info["range_transfer_seconds"],
            "models": {
                name: {
                    "training_seconds": item["training_seconds"],
                    "test_relative_l2_mean": item["relative_l2_mean"],
                }
                for name, item in results["models"].items()
            },
            "full_dataset_download": False,
            "physical_solver_calls": 0,
        }
    except Exception as exc:
        write_json(run_dir / "failure.json", {
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "note": "Failure evidence retained. Do not retry before diagnosing the recorded cause.",
        })
        raise


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))

"""Run the frozen Darcy nonuniform-input / alternate-query diagnostic view.

The view reuses the completed bounded Darcy pilot arrays and its exact case
split.  It deliberately performs no new PDEBench download and no physical
solver call.  Input values are observed at a deterministic irregular subset of
the 32x32 nodes; targets are bilinearly interpolated at a separate set of
continuous query points.  All four methods see the same derived view.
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

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_hro_general_darcy_pilot import Predictor, graph_edges, write_json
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


SEED = 20261207
UPDATES = 200
BATCH_SIZE = 8
HRO_VARIANT = os.environ.get("HRO_GENERAL_VARIANT", "control")
LOSS_MODE = os.environ.get("HRO_GENERAL_LOSS", "mse")
INPUT_POINT_COUNT = int(os.environ.get("HRO_GENERAL_INPUT_POINTS", "512"))
QUERY_POINT_COUNT = int(os.environ.get("HRO_GENERAL_QUERY_POINTS", "512"))
if INPUT_POINT_COUNT < 8 or QUERY_POINT_COUNT < 1:
    raise ValueError("sampling point counts are invalid")
SOURCE_RUN = ROOT / ".batch_runtime" / "hro_general_operator_20261204" / (
    "darcy_pilot_20261204T195820Z"
)


def make_run_directory() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / ".batch_runtime" / "hro_general_operator_20261204" / (
        f"darcy_sampling_{HRO_VARIANT}_{stamp}"
    )
    path.mkdir(parents=True, exist_ok=False)
    return path


def bilinear_sample(fields: torch.Tensor, coordinates: torch.Tensor,
                    x_bounds: tuple[float, float], y_bounds: tuple[float, float]) -> torch.Tensor:
    """Sample [B,H,W] fields at [Q,2] x/y points with align-corners bilinear interpolation."""
    if fields.ndim != 3 or coordinates.ndim != 2 or coordinates.shape[-1] != 2:
        raise ValueError("fields must be [batch,height,width] and coordinates [queries,2]")
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    normalized = coordinates.new_empty((coordinates.shape[0], 2))
    normalized[:, 0] = 2.0 * (coordinates[:, 0] - x0) / (x1 - x0) - 1.0
    normalized[:, 1] = 2.0 * (coordinates[:, 1] - y0) / (y1 - y0) - 1.0
    grid = normalized.view(1, -1, 1, 2).expand(fields.shape[0], -1, -1, -1)
    sampled = F.grid_sample(
        fields.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return sampled[:, 0, :, 0].unsqueeze(-1)


def load_view() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    if not SOURCE_RUN.is_dir():
        raise FileNotFoundError(f"completed Darcy source run is missing: {SOURCE_RUN}")
    arrays_path = SOURCE_RUN / "selected_data_and_predictions.npz"
    selection_path = SOURCE_RUN / "data_selection.json"
    with np.load(arrays_path, allow_pickle=False) as arrays:
        selected_case_ids = np.asarray(arrays["selected_case_ids"], dtype=np.int64)
        coefficients = np.asarray(arrays["coefficients_32x32"], dtype=np.float32)
        pressure = np.asarray(arrays["pressure_32x32"], dtype=np.float32)
        base_coordinates = np.asarray(arrays["query_coordinates"], dtype=np.float32)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if coefficients.shape != (len(selected_case_ids), 32, 32):
        raise ValueError(f"unexpected saved Darcy coefficient shape: {coefficients.shape}")
    if pressure.shape != coefficients.shape or base_coordinates.shape != (1024, 2):
        raise ValueError("saved Darcy source arrays have incompatible shapes")
    if not (np.isfinite(coefficients).all() and np.isfinite(pressure).all()):
        raise ValueError("saved Darcy source arrays contain non-finite values")

    rng = np.random.default_rng(SEED)
    # A seeded weighted draw creates visibly irregular node density while
    # keeping every input point on the original observed mesh.
    center = base_coordinates.mean(axis=0)
    radius = np.linalg.norm(base_coordinates - center, axis=1)
    sampling_weights = 0.35 + 1.65 * (radius / radius.max())
    sampling_weights = sampling_weights / sampling_weights.sum()
    input_indices = np.sort(
        rng.choice(len(base_coordinates), size=INPUT_POINT_COUNT, replace=False, p=sampling_weights)
    )
    x_bounds = (float(base_coordinates[:, 0].min()), float(base_coordinates[:, 0].max()))
    y_bounds = (float(base_coordinates[:, 1].min()), float(base_coordinates[:, 1].max()))
    query_coordinates = np.column_stack(
        (
            rng.uniform(x_bounds[0], x_bounds[1], size=QUERY_POINT_COUNT),
            rng.uniform(y_bounds[0], y_bounds[1], size=QUERY_POINT_COUNT),
        )
    ).astype(np.float32)
    input_coordinates = base_coordinates[input_indices].copy()

    inputs = torch.from_numpy(coefficients.reshape(len(selected_case_ids), -1)[:, input_indices, None].copy())
    pressure_tensor = torch.from_numpy(pressure.copy())
    query_tensor = torch.from_numpy(query_coordinates)
    targets = bilinear_sample(pressure_tensor, query_tensor, x_bounds, y_bounds)
    # [cases, queries, 1]
    targets = targets.to(torch.float32)
    selected_index = {int(case_id): index for index, case_id in enumerate(selected_case_ids)}
    split_case_ids = selection["split_case_ids"]
    split_indices = {
        name: torch.as_tensor([selected_index[int(case_id)] for case_id in values], dtype=torch.long)
        for name, values in split_case_ids.items()
    }
    info = {
        "source_run_bundle": str(SOURCE_RUN),
        "source_case_ids": selected_case_ids.tolist(),
        "split_case_ids": split_case_ids,
        "input_point_count": INPUT_POINT_COUNT,
        "query_point_count": QUERY_POINT_COUNT,
        "input_sampling_rule": "seeded weighted without-replacement draw from 32x32 observed nodes; radial weight increases with distance from domain center",
        "query_sampling_rule": "seeded independent continuous uniform x/y points over the same rectangular domain",
        "seed": SEED,
        "input_coordinate_bounds": [list(x_bounds), list(y_bounds)],
        "input_density_weight_min_max": [float(sampling_weights.min()), float(sampling_weights.max())],
        "input_indices": input_indices.tolist(),
        "range_bytes_fetched": 0,
        "physical_solver_calls": 0,
        "full_dataset_download": False,
    }
    return (
        torch.from_numpy(input_coordinates),
        inputs,
        query_tensor,
        targets,
        info,
    )


def make_models(input_coordinates: torch.Tensor, bounds: tuple[tuple[float, float], ...]):
    point_config = PointOperatorConfig(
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
    hro_config = make_hro_general_config(
        spatial_dim=2,
        input_channels=1,
        output_channels=1,
        variant=HRO_VARIANT,
        transient=False,
    )
    hro_model = HROGeneralOperator(hro_config)
    edges = graph_edges(input_coordinates)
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
    deeponet_model = PointDeepONet(point_config)
    torch.manual_seed(SEED + 104)
    graph_model = GraphNeuralOperator(point_config)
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
    input_coordinates: torch.Tensor,
    inputs: torch.Tensor,
    query_coordinates: torch.Tensor,
    times: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    values = inputs.index_select(0, indices)
    if predictor.name == "FNO":
        grid = predictor.adapter.rasterize(input_coordinates, values)
        field_grid = predictor.model(grid, times.expand(len(indices), -1))
        return predictor.adapter.sample(field_grid, query_coordinates)[:, 0]
    kwargs = {"edge_index": predictor.edges} if predictor.name in {"HRO-General", "Graph operator"} else {}
    return predictor.model(
        input_coordinates,
        values,
        query_coordinates,
        times.expand(len(indices), -1),
        **kwargs,
    )[:, 0]


def validation_loss(
    predictor: Predictor,
    input_coordinates: torch.Tensor,
    inputs: torch.Tensor,
    query_coordinates: torch.Tensor,
    targets: torch.Tensor,
    times: torch.Tensor,
    indices: torch.Tensor,
    target_mean: torch.Tensor,
    target_scale: torch.Tensor,
) -> float:
    predictor.model.eval()
    losses = []
    with torch.no_grad():
        for start in range(0, len(indices), BATCH_SIZE):
            group = indices[start : start + BATCH_SIZE]
            prediction = predict_group(
                predictor, input_coordinates, inputs, query_coordinates, times, group
            )
            target = targets.index_select(0, group)
            if LOSS_MODE == "relative_l2":
                prediction_native = prediction * target_scale + target_mean
                target_native = target * target_scale + target_mean
                delta = prediction_native - target_native
                axes = tuple(range(1, delta.ndim))
                case_relative = torch.linalg.vector_norm(delta, dim=axes) / torch.linalg.vector_norm(
                    target_native, dim=axes
                ).clamp_min(1e-12)
                losses.append(torch.mean(case_relative).item())
            else:
                losses.append(torch.mean((prediction - target) ** 2).item())
    predictor.model.train()
    return float(np.mean(losses))


def fit(
    predictor: Predictor,
    input_coordinates: torch.Tensor,
    inputs: torch.Tensor,
    query_coordinates: torch.Tensor,
    targets: torch.Tensor,
    times: torch.Tensor,
    train_indices: torch.Tensor,
    validation_indices: torch.Tensor,
    run_dir: Path,
    target_mean: torch.Tensor,
    target_scale: torch.Tensor,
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
        prediction = predict_group(
            predictor, input_coordinates, inputs, query_coordinates, times, indices
        )
        target = targets.index_select(0, indices)
        if LOSS_MODE == "relative_l2":
            prediction_native = prediction * target_scale + target_mean
            target_native = target * target_scale + target_mean
            delta = prediction_native - target_native
            axes = tuple(range(1, delta.ndim))
            loss = torch.mean(
                torch.linalg.vector_norm(delta, dim=axes)
                / torch.linalg.vector_norm(target_native, dim=axes).clamp_min(1e-12)
            )
        else:
            loss = torch.mean((prediction - target) ** 2)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{predictor.name} produced a non-finite training loss")
        loss.backward()
        optimizer.step()
        if update % 20 == 0 or update == UPDATES:
            score = validation_loss(
                predictor,
                input_coordinates,
                inputs,
                query_coordinates,
                targets,
                times,
                validation_indices,
                target_mean,
                target_scale,
            )
            if score < best_loss:
                best_loss = score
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
        "loss_mode": LOSS_MODE,
    }


def evaluate(
    predictor: Predictor,
    input_coordinates: torch.Tensor,
    inputs: torch.Tensor,
    query_coordinates: torch.Tensor,
    targets_native: torch.Tensor,
    target_mean: torch.Tensor,
    target_scale: torch.Tensor,
    times: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[dict, np.ndarray]:
    predictor.model.eval()
    relative = []
    rmse = []
    predictions = []
    with torch.no_grad():
        for start in range(0, len(indices), BATCH_SIZE):
            group = indices[start : start + BATCH_SIZE]
            standardized = predict_group(
                predictor, input_coordinates, inputs, query_coordinates, times, group
            )
            prediction = standardized * target_scale + target_mean
            truth = targets_native.index_select(0, group)
            delta = prediction - truth
            axes = tuple(range(1, delta.ndim))
            relative_values = torch.linalg.vector_norm(delta, dim=axes) / torch.linalg.vector_norm(
                truth, dim=axes
            ).clamp_min(1e-12)
            rmse_values = torch.sqrt(torch.mean(delta.square(), dim=axes))
            relative.extend(relative_values.tolist())
            rmse.extend(rmse_values.tolist())
            predictions.append(prediction.cpu().numpy())
    predictor.model.train()
    return (
        {
            "relative_l2_mean": float(np.mean(relative)),
            "relative_l2_std_cases": float(np.std(relative, ddof=1)),
            "rmse_native_mean": float(np.mean(rmse)),
            "rmse_native_std_cases": float(np.std(rmse, ddof=1)),
            "test_case_count": len(indices),
        },
        np.concatenate(predictions, axis=0),
    )


def run() -> dict:
    torch.set_num_threads(1)
    np.random.seed(SEED)
    run_dir = make_run_directory()
    protocol = {
        "objective": "Darcy discretization-transfer diagnostic using a saved bounded source view; not a final benchmark result.",
        "task": "PDEBench 2D Darcy flow beta=1.0, nonuniform input and alternate query sampling",
        "methods": ["HRO-General", "FNO", "DeepONet", "Graph operator"],
        "hro_variant": HRO_VARIANT,
        "loss_mode": LOSS_MODE,
        "same_saved_case_split_for_all_methods": True,
        "seed": SEED,
        "updates_per_method": UPDATES,
        "batch_size": BATCH_SIZE,
        "input_point_count": INPUT_POINT_COUNT,
        "query_point_count": QUERY_POINT_COUNT,
        "source_data_reused": True,
        "new_pdebench_download": False,
        "physical_solver_calls": 0,
        "full_dataset_download": False,
        "arxiv_edits": 0,
        "github_pushes": 0,
    }
    write_json(run_dir / "protocol.json", protocol)
    try:
        input_coordinates, input_native, query_coordinates, target_native, data_info = load_view()
        train_indices = torch.as_tensor(
            [int(case_id) for case_id in data_info["split_case_ids"]["train"]], dtype=torch.long
        )
        # Convert case IDs to local array positions; the source run uses a
        # contiguous window, so this is deterministic and auditable.
        selected_ids = np.asarray(data_info["source_case_ids"], dtype=np.int64)
        positions = {int(case_id): index for index, case_id in enumerate(selected_ids)}
        train_indices = torch.as_tensor(
            [positions[int(case_id)] for case_id in data_info["split_case_ids"]["train"]], dtype=torch.long
        )
        validation_indices = torch.as_tensor(
            [positions[int(case_id)] for case_id in data_info["split_case_ids"]["validation"]], dtype=torch.long
        )
        test_indices = torch.as_tensor(
            [positions[int(case_id)] for case_id in data_info["split_case_ids"]["test"]], dtype=torch.long
        )
        data_info["local_split_indices"] = {
            "train": train_indices.tolist(),
            "validation": validation_indices.tolist(),
            "test": test_indices.tolist(),
        }
        write_json(run_dir / "data_selection.json", data_info)

        input_mean = input_native.index_select(0, train_indices).mean()
        input_scale = input_native.index_select(0, train_indices).std().clamp_min(1e-8)
        target_mean = target_native.index_select(0, train_indices).mean()
        target_scale = target_native.index_select(0, train_indices).std().clamp_min(1e-8)
        inputs = (input_native - input_mean) / input_scale
        targets = (target_native - target_mean) / target_scale
        times = torch.ones(1, dtype=torch.float32)
        bounds = (
            tuple(data_info["input_coordinate_bounds"][0]),
            tuple(data_info["input_coordinate_bounds"][1]),
        )
        torch.manual_seed(SEED)
        predictors = make_models(input_coordinates, bounds)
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
            "source_selected_case_ids": selected_ids,
            "test_case_ids": np.asarray(data_info["split_case_ids"]["test"], dtype=np.int64),
            "input_coordinates": input_coordinates.numpy(),
            "query_coordinates": query_coordinates.numpy(),
            "input_fields": input_native.numpy(),
            "target_query_fields": target_native.numpy(),
        }
        replay_checks = {}
        for predictor in predictors:
            training = fit(
                predictor,
                input_coordinates,
                inputs,
                query_coordinates,
                targets,
                times,
                train_indices,
                validation_indices,
                run_dir,
                target_mean,
                target_scale,
            )
            checkpoint_path = run_dir / training["checkpoint"]
            loaded_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            predictor.model.load_state_dict(loaded_state, strict=True)
            testing, prediction = evaluate(
                predictor,
                input_coordinates,
                inputs,
                query_coordinates,
                target_native,
                target_mean,
                target_scale,
                times,
                test_indices,
            )
            repeated_metrics, repeated_prediction = evaluate(
                predictor,
                input_coordinates,
                inputs,
                query_coordinates,
                target_native,
                target_mean,
                target_scale,
                times,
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
            "This is a one-seed sampling-transfer diagnostic on the same Darcy cases and rectangular domain. "
            "It does not establish unseen-domain or material generalization."
        )
        write_json(run_dir / "results.json", results)
        return {
            "status": "completed",
            "run_directory": str(run_dir),
            "case_counts": {
                "train": len(train_indices),
                "validation": len(validation_indices),
                "test": len(test_indices),
            },
            "checkpoint_replay": replay["status"],
            "training_seconds_total": round(
                sum(item["training_seconds"] for item in results["models"].values()), 3
            ),
            "models": {
                name: {
                    "relative_l2_mean": item["relative_l2_mean"],
                    "training_seconds": item["training_seconds"],
                }
                for name, item in results["models"].items()
            },
            "physical_solver_calls": 0,
        }
    except Exception as exc:
        write_json(
            run_dir / "failure.json",
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "note": "Failure evidence retained; diagnose before any new run.",
            },
        )
        raise


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))

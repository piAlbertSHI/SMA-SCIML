"""Run a bounded shared-comparator pilot on PDEBench diffusion-sorption."""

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdebench_http_range import HTTPRangeFile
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


FILE_ID = 133020
FILE_SIZE = 4_217_044_280
FILE_MD5 = "9d466d1213065619d087319e16d9a938"
SEED = 20261205
CASE_COUNT = 64
SPATIAL_STEP = 4
TIME_INDICES = np.arange(10, 101, 10, dtype=np.int64)
BATCH_SIZE = 8
HRO_VARIANT = os.environ.get("HRO_GENERAL_VARIANT", "control")
LOSS_MODE = os.environ.get("HRO_GENERAL_LOSS", "mse")
UPDATES = int(os.environ.get("HRO_GENERAL_UPDATES", "200"))
if UPDATES < 1:
    raise ValueError("HRO_GENERAL_UPDATES must be positive")
if LOSS_MODE not in {"mse", "relative_l2"}:
    raise ValueError(f"unsupported HRO_GENERAL_LOSS={LOSS_MODE!r}")


def screen_hro_config():
    return make_hro_general_config(
        spatial_dim=1,
        input_channels=1,
        output_channels=1,
        variant=HRO_VARIANT,
        transient=True,
    )


def make_run_directory() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / ".batch_runtime" / "hro_general_operator_20261204" / (
        f"diff_sorp_{HRO_VARIANT}_{stamp}"
    )
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_subset() -> tuple[np.ndarray, np.ndarray, dict]:
    saved_source = os.environ.get("HRO_GENERAL_DATA_SOURCE_DIR")
    if saved_source:
        source_dir = Path(saved_source).resolve()
        arrays_path = source_dir / "selected_data_and_predictions.npz"
        selection_path = source_dir / "data_selection.json"
        if not arrays_path.is_file() or not selection_path.is_file():
            raise FileNotFoundError(
                "offline diffusion-sorption source needs selected_data_and_predictions.npz "
                "and data_selection.json"
            )
        with np.load(arrays_path, allow_pickle=False) as arrays:
            initial = np.asarray(arrays["input_initial_fields"], dtype=np.float32)
            selected = np.asarray(arrays["target_transient_fields"], dtype=np.float32)
            case_ids = np.asarray(arrays["selected_case_ids"], dtype=np.int64)
        info = json.loads(selection_path.read_text(encoding="utf-8"))
        if initial.shape != (CASE_COUNT, 256, 1):
            raise ValueError(f"offline diffusion-sorption input shape is invalid: {initial.shape}")
        if selected.shape != (CASE_COUNT, len(TIME_INDICES), 256, 1):
            raise ValueError(f"offline diffusion-sorption target shape is invalid: {selected.shape}")
        if case_ids.tolist() != info.get("selected_case_ids"):
            raise ValueError("offline source case IDs do not match the saved selection record")
        if not (np.isfinite(initial).all() and np.isfinite(selected).all()):
            raise ValueError("offline source fields contain non-finite values")
        info = dict(info)
        info["selected_case_ids"] = case_ids.tolist()
        info["range_bytes_fetched"] = 0
        info["range_transfer_seconds"] = 0.0
        info["source_reused_from_run"] = str(source_dir)
        info["source_read_mode"] = "existing local selected fields; no PDEBench download"
        return initial, selected, info

    window_start = int(np.random.default_rng(SEED).integers(0, 10_000 - CASE_COUNT + 1))
    case_ids = np.arange(window_start, window_start + CASE_COUNT, dtype=np.int64)
    remote = HTTPRangeFile(
        FILE_ID,
        block_size=4 * 1024 * 1024,
        cache_blocks=8,
        max_fetch_bytes=128 * 1024 * 1024,
        timeout=30.0,
    )
    started = time.perf_counter()
    rows = []
    with h5py.File(remote, "r") as dataset:
        for case_id in case_ids:
            key = f"{int(case_id):04d}/data"
            if key not in dataset:
                raise KeyError(f"selected PDEBench diffusion-sorption dataset is missing {key}")
            field = dataset[key]
            if field.shape != (101, 1024, 1):
                raise ValueError(f"unexpected diffusion-sorption shape for case {case_id}: {field.shape}")
            rows.append(np.asarray(field[:], dtype=np.float32))
    if remote.size != FILE_SIZE:
        raise ValueError(f"PDEBench file size changed: expected {FILE_SIZE}, got {remote.size}")
    raw = np.stack(rows)
    if not np.isfinite(raw).all():
        raise ValueError("selected diffusion-sorption cases contain non-finite values")
    selected = raw[:, TIME_INDICES, ::SPATIAL_STEP, :].copy()
    initial = raw[:, 0, ::SPATIAL_STEP, :].copy()
    info = {
        "file_id": FILE_ID,
        "file_name": "1D_diff-sorp_NA_NA.h5",
        "file_size_bytes": FILE_SIZE,
        "file_md5_from_dataverse_catalog": FILE_MD5,
        "source_case_count": 10_000,
        "case_selection_method": "seeded contiguous window; bounded pipeline/cost pilot only",
        "selected_case_window_start": window_start,
        "selected_case_ids": case_ids.tolist(),
        "split_case_ids": {},
        "source_field_shape": [101, 1024, 1],
        "used_input_shape": list(initial.shape[1:]),
        "used_target_shape": list(selected.shape[1:]),
        "selected_time_indices": TIME_INDICES.tolist(),
        "normalized_query_times": (TIME_INDICES / 100.0).tolist(),
        "spatial_subsample_step": SPATIAL_STEP,
        "range_bytes_fetched": int(remote.bytes_fetched),
        "range_transfer_seconds": round(time.perf_counter() - started, 3),
        "coordinate_rule": "uniform x in [0, 1]; model time is dimensionless t/T (snapshot index / 100)",
    }
    return initial, selected, info


def make_models(coordinates: torch.Tensor):
    config = PointOperatorConfig(
        spatial_dim=1, input_channels=1, output_channels=1,
        width=16, rank=24, fourier_bands=4, graph_layers=2, nearest_nodes=8,
    )
    torch.manual_seed(SEED + 101)
    hro_config = screen_hro_config()
    hro_model = HROGeneralOperator(hro_config)
    edges = graph_edges(coordinates)
    adapter = RegularGridPointAdapter((256,), ((0.0, 1.0),), neighbors=8, power=2.0)
    torch.manual_seed(SEED + 102)
    fno_model = RegularGridFNO(
        spatial_dim=1, input_channels=1, output_channels=1,
        width=16, modes=8, layers=3, fourier_bands=4,
    )
    torch.manual_seed(SEED + 103)
    deeponet_model = PointDeepONet(config)
    torch.manual_seed(SEED + 104)
    graph_model = GraphNeuralOperator(config)
    return [
        Predictor("HRO-General", hro_model, edges=edges),
        Predictor("FNO", fno_model, adapter=adapter),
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
    rel_cases = []
    rmse_cases = []
    rel_by_time = [[] for _ in range(targets_native.shape[1])]
    predictions = []
    with torch.no_grad():
        for start in range(0, len(indices), BATCH_SIZE):
            group = indices[start:start + BATCH_SIZE]
            normalized_prediction = predict_group(
                predictor, coordinates, inputs, times, group
            )
            prediction = normalized_prediction * target_scale + target_mean
            truth = targets_native.index_select(0, group)
            difference = prediction - truth
            axes = (1, 2, 3)
            rel = torch.linalg.vector_norm(difference, dim=axes) / torch.linalg.vector_norm(
                truth, dim=axes
            ).clamp_min(1e-12)
            rmse = torch.sqrt(torch.mean(difference.square(), dim=axes))
            rel_cases.extend(rel.tolist())
            rmse_cases.extend(rmse.tolist())
            for time_index in range(truth.shape[1]):
                delta = difference[:, time_index]
                field = truth[:, time_index]
                local_rel = torch.linalg.vector_norm(delta, dim=(1, 2)) / torch.linalg.vector_norm(
                    field, dim=(1, 2)
                ).clamp_min(1e-12)
                rel_by_time[time_index].extend(local_rel.tolist())
            predictions.append(prediction.cpu().numpy())
    predictor.model.train()
    result = {
        "relative_l2_mean": float(np.mean(rel_cases)),
        "relative_l2_std_cases": float(np.std(rel_cases, ddof=1)),
        "rmse_native_mean": float(np.mean(rmse_cases)),
        "rmse_native_std_cases": float(np.std(rmse_cases, ddof=1)),
        "test_case_count": len(indices),
        "time_resolved_relative_l2_mean": [float(np.mean(values)) for values in rel_by_time],
    }
    return result, np.concatenate(predictions, axis=0)


def fit(
    predictor: Predictor,
    coordinates: torch.Tensor,
    inputs: torch.Tensor,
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
    start = time.perf_counter()
    for update in range(1, UPDATES + 1):
        sampled = rng.choice(train_indices.numpy(), size=batch_size, replace=True)
        indices = torch.as_tensor(sampled, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        prediction = predict_group(predictor, coordinates, inputs, times, indices)
        target = targets.index_select(0, indices)
        if LOSS_MODE == "relative_l2":
            prediction_native = prediction * target_scale + target_mean
            target_native = target * target_scale + target_mean
            delta = prediction_native - target_native
            loss = torch.mean(
                torch.linalg.vector_norm(delta, dim=(1, 2, 3))
                / torch.linalg.vector_norm(target_native, dim=(1, 2, 3)).clamp_min(1e-12)
            )
        else:
            loss = torch.mean((prediction - target).square())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{predictor.name} produced a non-finite training loss")
        loss.backward()
        optimizer.step()
        if update % 20 == 0 or update == UPDATES:
            predictor.model.eval()
            with torch.no_grad():
                val_prediction = predict_group(
                    predictor, coordinates, inputs, times, validation_indices
                )
                val_target = targets.index_select(0, validation_indices)
                if LOSS_MODE == "relative_l2":
                    val_prediction_native = val_prediction * target_scale + target_mean
                    val_target_native = val_target * target_scale + target_mean
                    val_delta = val_prediction_native - val_target_native
                    val_loss = torch.mean(
                        torch.linalg.vector_norm(val_delta, dim=(1, 2, 3))
                        / torch.linalg.vector_norm(
                            val_target_native, dim=(1, 2, 3)
                        ).clamp_min(1e-12)
                    ).item()
                else:
                    val_loss = torch.mean((val_prediction - val_target).square()).item()
            predictor.model.train()
            if val_loss < best_loss:
                best_loss = val_loss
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
        "loss_mode": LOSS_MODE,
        "training_seconds": round(time.perf_counter() - start, 3),
        "parameters": sum(parameter.numel() for parameter in predictor.model.parameters()),
        "checkpoint": checkpoint.name,
    }


def run() -> dict:
    torch.set_num_threads(1)
    np.random.seed(SEED)
    run_dir = make_run_directory()
    protocol = {
        "objective": "One-seed transient-task pipeline and CPU-cost pilot; not a final benchmark result.",
        "task": "PDEBench 1D diffusion-sorption",
        "methods": ["HRO-General", "FNO", "DeepONet", "Graph operator"],
        "hro_variant": HRO_VARIANT,
        "same_case_ids_split_and_query_points_for_all_methods": True,
        "seed": SEED,
        "sample_count": CASE_COUNT,
        "split": "70/10/20 condition-level over a seeded contiguous case window",
        "updates_per_method": UPDATES,
        "batch_size": BATCH_SIZE,
        "spatial_subsample_step": SPATIAL_STEP,
        "target_time_indices": TIME_INDICES.tolist(),
        "normalization": "global input/output mean and standard deviation fit on training cases only",
        "loss_mode": LOSS_MODE,
        "physical_solver_calls": 0,
        "full_dataset_download": False,
        "arxiv_edits": 0,
        "github_pushes": 0,
    }
    write_json(run_dir / "protocol.json", protocol)
    try:
        initial, selected_targets, data_info = load_subset()
        split_rng = np.random.default_rng(SEED + 1)
        permutation = split_rng.permutation(CASE_COUNT)
        train_count = round(CASE_COUNT * 0.70)
        validation_count = round(CASE_COUNT * 0.10)
        train_indices = torch.from_numpy(permutation[:train_count].copy()).long()
        validation_indices = torch.from_numpy(
            permutation[train_count:train_count + validation_count].copy()
        ).long()
        test_indices = torch.from_numpy(
            permutation[train_count + validation_count:].copy()
        ).long()
        selected_ids = data_info["selected_case_ids"]
        data_info["split_case_ids"] = {
            "train": [int(selected_ids[index]) for index in train_indices],
            "validation": [int(selected_ids[index]) for index in validation_indices],
            "test": [int(selected_ids[index]) for index in test_indices],
        }
        write_json(run_dir / "data_selection.json", data_info)

        coordinates = torch.linspace(0.0, 1.0, initial.shape[1]).unsqueeze(-1)
        times = torch.tensor(TIME_INDICES / 100.0, dtype=torch.float32)
        initial_native = torch.from_numpy(initial.reshape(CASE_COUNT, -1, 1).copy())
        targets_native = torch.from_numpy(
            selected_targets.reshape(CASE_COUNT, len(TIME_INDICES), -1, 1).copy()
        )
        input_mean = initial_native.index_select(0, train_indices).mean()
        input_scale = initial_native.index_select(0, train_indices).std().clamp_min(1e-8)
        target_mean = targets_native.index_select(0, train_indices).mean()
        target_scale = targets_native.index_select(0, train_indices).std().clamp_min(1e-8)
        inputs = (initial_native - input_mean) / input_scale
        targets = (targets_native - target_mean) / target_scale

        torch.manual_seed(SEED)
        predictors = make_models(coordinates)
        if HRO_VARIANT in {
            "capacity_transient_residual", "capacity_local_skip_field_residual"
        }:
            for predictor in predictors:
                if predictor.name == "HRO-General":
                    predictor.residual_baseline = lambda values, x_scale=input_scale, x_mean=input_mean, y_mean=target_mean, y_scale=target_scale: (
                        values * x_scale + x_mean - y_mean
                    ) / y_scale
        results = {
            "protocol": protocol,
            "data": data_info,
            "normalizers": {
                "input_mean": float(input_mean), "input_std": float(input_scale),
                "target_mean": float(target_mean), "target_std": float(target_scale),
                "fit_on": "training cases only",
            },
            "models": {},
        }
        predictions = {
            "selected_case_ids": np.asarray(selected_ids, dtype=np.int64),
            "test_case_ids": np.asarray(data_info["split_case_ids"]["test"], dtype=np.int64),
            "query_times": times.numpy(),
            "query_coordinates": coordinates.numpy(),
            "input_initial_fields": initial,
            "target_transient_fields": selected_targets,
        }
        replay_checks = {}
        for predictor in predictors:
            training = fit(
                predictor, coordinates, inputs, targets, times,
                train_indices, validation_indices, run_dir, target_mean, target_scale,
            )
            checkpoint_path = run_dir / training["checkpoint"]
            loaded_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            predictor.model.load_state_dict(loaded_state, strict=True)
            testing, prediction = evaluate(
                predictor, coordinates, inputs, targets_native, times,
                target_mean, target_scale, test_indices,
            )
            repeated_metrics, repeated_prediction = evaluate(
                predictor, coordinates, inputs, targets_native, times,
                target_mean, target_scale, test_indices,
            )
            metric_delta = max(
                abs(testing[key] - repeated_metrics[key])
                for key in (
                    "relative_l2_mean", "relative_l2_std_cases",
                    "rmse_native_mean", "rmse_native_std_cases",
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
            "status": "passed" if all(v["metrics_replay_passed"] for v in replay_checks.values()) else "failed",
            "models": replay_checks,
            "prediction_arrays_saved": True,
            "physical_solver_calls": 0,
        }
        write_json(run_dir / "replay_check.json", replay)
        results["interpretation_boundary"] = (
            "Single-seed, contiguous-window pilot. It verifies the transient shared-model path and "
            "costs; it does not replace random full-range sampling or the cross-PDE matrix."
        )
        write_json(run_dir / "results.json", results)
        return {
            "status": "completed",
            "run_directory": str(run_dir),
            "sample_window": [int(selected_ids[0]), int(selected_ids[-1])],
            "case_counts": {
                "train": len(train_indices), "validation": len(validation_indices), "test": len(test_indices),
            },
            "range_bytes_fetched": data_info["range_bytes_fetched"],
            "transfer_seconds": data_info["range_transfer_seconds"],
            "training_seconds_total": round(sum(
                item["training_seconds"] for item in results["models"].values()
            ), 3),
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
        write_json(run_dir / "failure.json", {
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "note": "Failure evidence retained; diagnose before any new data read.",
        })
        raise


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))

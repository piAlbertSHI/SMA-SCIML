"""Replay completed Darcy pilot checkpoints and preserve compact test evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_hro_general_darcy_pilot import (  # noqa: E402
    SEED,
    batch_prediction,
    load_darcy_subset,
    make_predictors,
    mesh_coordinates,
    test_metrics,
    write_json,
)


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    arguments = parser.parse_args()
    run_dir = arguments.run_dir.resolve()
    allowed_root = (ROOT / ".batch_runtime" / "hro_general_operator_20261204").resolve()
    if allowed_root not in run_dir.parents or not run_dir.is_dir():
        raise ValueError("run-dir must name an existing HRO-General 2026-12-04 local run bundle")
    replay_path = run_dir / "replay_check.json"
    if replay_path.exists():
        raise FileExistsError("replay_check.json already exists; choose an untouched run bundle")

    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    saved_selection = json.loads((run_dir / "data_selection.json").read_text(encoding="utf-8"))
    coefficients, pressure, x_axis, y_axis, data_info = load_darcy_subset()
    if data_info["selected_case_ids"] != saved_selection["selected_case_ids"]:
        raise ValueError("reloaded source cases do not match the original pilot selection")
    if data_info["selected_case_window_start"] != saved_selection["selected_case_window_start"]:
        raise ValueError("reloaded source window does not match the saved pilot protocol")

    coordinates = mesh_coordinates(x_axis, y_axis)
    input_native = torch.from_numpy(coefficients.reshape(len(coefficients), -1, 1).copy())
    target_native = torch.from_numpy(pressure.reshape(len(pressure), -1, 1).copy())
    normalizers = results["normalizers"]
    x_mean = torch.tensor(normalizers["input_mean"], dtype=input_native.dtype)
    x_scale = torch.tensor(normalizers["input_std"], dtype=input_native.dtype)
    y_mean = torch.tensor(normalizers["target_mean"], dtype=target_native.dtype)
    y_scale = torch.tensor(normalizers["target_std"], dtype=target_native.dtype)
    inputs = (input_native - x_mean) / x_scale

    lookup = {case_id: index for index, case_id in enumerate(data_info["selected_case_ids"])}
    test_ids = saved_selection["split_case_ids"]["test"]
    test_indices = torch.tensor([lookup[int(case_id)] for case_id in test_ids], dtype=torch.long)
    test_targets = target_native.index_select(0, test_indices).numpy()

    x_min, x_max = float(x_axis.min()), float(x_axis.max())
    y_min, y_max = float(y_axis.min()), float(y_axis.max())
    torch.manual_seed(SEED)
    predictors = make_predictors(coordinates, ((x_min, x_max), (y_min, y_max)))
    prediction_arrays: dict[str, np.ndarray] = {
        "case_ids": np.asarray(test_ids, dtype=np.int64),
        "query_coordinates": coordinates.numpy(),
        "target_pressure": test_targets,
    }
    checks: dict[str, dict] = {}

    for predictor in predictors:
        original = results["models"][predictor.name]
        checkpoint = run_dir / original["checkpoint"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        predictor.model.load_state_dict(state, strict=True)
        replayed = test_metrics(
            predictor, coordinates, inputs, target_native,
            y_mean, y_scale, test_indices,
        )
        max_metric_delta = max(
            abs(replayed[key] - original[key])
            for key in (
                "relative_l2_mean", "relative_l2_std_cases",
                "rmse_native_mean", "rmse_native_std_cases",
            )
        )
        groups = []
        with torch.no_grad():
            for start in range(0, len(test_indices), 8):
                group = test_indices[start:start + 8]
                normalized_prediction = batch_prediction(predictor, coordinates, inputs, group)
                groups.append((normalized_prediction * y_scale + y_mean).cpu().numpy())
        prediction = np.concatenate(groups, axis=0)
        prediction_arrays[predictor.name.replace(" ", "_").replace("-", "_")] = prediction
        checks[predictor.name] = {
            "checkpoint_loaded_strictly": True,
            "metric_replay_max_absolute_delta": float(max_metric_delta),
            "metrics_match": bool(max_metric_delta <= 1e-7),
            "prediction_shape": list(prediction.shape),
        }

    evidence_data_path = run_dir / "selected_data_and_predictions.npz"
    np.savez_compressed(
        evidence_data_path,
        selected_case_ids=np.asarray(data_info["selected_case_ids"], dtype=np.int64),
        coefficients_32x32=coefficients,
        pressure_32x32=pressure,
        **prediction_arrays,
    )
    replay_record = {
        "status": "passed" if all(item["metrics_match"] for item in checks.values()) else "failed",
        "source_reloaded_by_http_ranges": True,
        "additional_range_bytes_fetched": data_info["range_bytes_fetched"],
        "source_case_ids_match": True,
        "test_case_count": len(test_ids),
        "models": checks,
        "compact_data_and_prediction_file": evidence_data_path.name,
        "physical_solver_calls": 0,
        "github_pushes": 0,
        "arxiv_edits": 0,
    }
    write_json(replay_path, replay_record)
    print(json.dumps(replay_record, indent=2, sort_keys=True))
    if replay_record["status"] != "passed":
        raise RuntimeError("one or more checkpoint replay metrics did not match")
    return replay_record


if __name__ == "__main__":
    main()

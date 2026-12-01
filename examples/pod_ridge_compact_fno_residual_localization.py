"""Localize compact FNO2D residual-screen errors using saved OOF predictions.

This diagnostic performs no training. It compares the compact FNO2D residual
predictions with the matched POD/Ridge base across held-out cases, archived
stages/cycles, time intervals and radial bands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from examples import fno2d_case_cv as data_source
from examples import pod_ridge_compact_fno_residual_followup as compact_source
from examples import pod_ridge_fno_residual_cv as residual_source


ROOT = Path(__file__).resolve().parents[1]
COMPACT_RUN = ROOT / "evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/pod_ridge_compact_fno_localization_20261201_r1"
CHANNELS = {0: "SMA temperature", 1: "HTF temperature"}
SEEDS = tuple(residual_source.SEEDS)


def _key(case_hash: Any, cycle: Any, stage: Any) -> tuple[str, int, int]:
    return str(case_hash), int(cycle), int(stage)


def _records(path: Path) -> dict[tuple[str, int, int], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as saved:
        values = {name: saved[name] for name in saved.files}
    result = {}
    for index in range(len(values["truth"])):
        key = _key(values["case_sha256"][index], values["cycle"][index], values["stage"][index])
        if key in result:
            raise ValueError(f"duplicate held-out record: {key}")
        result[key] = {
            "prediction": np.asarray(values["prediction"][index], dtype=np.float64),
            "truth": np.asarray(values["truth"][index], dtype=np.float64),
            "parameter_group": int(values["parameter_group"][index]),
        }
    return result


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(prediction, dtype=np.float64) - truth))))


def _score_rows(
    prediction: np.ndarray,
    truth: np.ndarray,
    rows: np.ndarray,
    *,
    channel: int | None = None,
    time_indices: np.ndarray | None = None,
    radial_indices: np.ndarray | None = None,
) -> float:
    selected_prediction = prediction[rows]
    selected_truth = truth[rows]
    if channel is not None:
        selected_prediction = selected_prediction[:, channel : channel + 1]
        selected_truth = selected_truth[:, channel : channel + 1]
    if time_indices is not None:
        selected_prediction = selected_prediction[:, :, time_indices, :]
        selected_truth = selected_truth[:, :, time_indices, :]
    if radial_indices is not None:
        selected_prediction = selected_prediction[:, :, :, radial_indices]
        selected_truth = selected_truth[:, :, :, radial_indices]
    if selected_prediction.size == 0:
        raise ValueError("an error-localization partition is empty")
    return _rmse(selected_prediction, selected_truth)


def _metric_record(base_rmse: float, seed_values: list[float]) -> dict[str, Any]:
    mean = float(np.mean(seed_values))
    return {
        "pod_ridge_rmse_K": float(base_rmse),
        "compact_fno2d_mean_rmse_K": mean,
        "compact_fno2d_seed_sd_K": float(np.std(seed_values, ddof=1)),
        "mean_change_vs_pod_ridge_K": float(mean - base_rmse),
        "mean_change_vs_pod_ridge_percent": None if base_rmse == 0.0 else float(100.0 * (mean / base_rmse - 1.0)),
        "seed_values_K": [float(value) for value in seed_values],
    }


def _metric_partition(
    prediction_by_seed: dict[int, np.ndarray],
    base_prediction: np.ndarray,
    truth: np.ndarray,
    rows: np.ndarray,
    *,
    channel: int | None = None,
    time_indices: np.ndarray | None = None,
    radial_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    base_rmse = _score_rows(
        base_prediction, truth, rows, channel=channel,
        time_indices=time_indices, radial_indices=radial_indices,
    )
    seed_values = [
        _score_rows(
            prediction_by_seed[seed], truth, rows, channel=channel,
            time_indices=time_indices, radial_indices=radial_indices,
        )
        for seed in SEEDS
    ]
    return _metric_record(base_rmse, seed_values)


def _load_predictions(data: dict[str, Any]) -> tuple[list[dict[str, Any]], np.ndarray, dict[int, np.ndarray], np.ndarray, np.ndarray]:
    folds = data_source._folds(data)
    expected = {
        _key(data["case_hashes"][index], data["cycles"][index], data["stages"][index]): index
        for index in range(len(data["fields"]))
    }
    if len(expected) != len(data["fields"]):
        raise ValueError("training archive contains duplicate case/stage/cycle records")

    baseline_records: dict[tuple[str, int, int], dict[str, Any]] = {}
    neural_records = {seed: {} for seed in SEEDS}
    for fold in folds:
        fold_number = int(fold["fold"])
        baseline_path = compact_source.REFERENCE / "baselines" / f"fold_{fold_number:02d}" / "POD_Ridge_validation_predictions.npz"
        for key, record in _records(baseline_path).items():
            if key in baseline_records:
                raise ValueError(f"POD/Ridge case appears in multiple outer folds: {key}")
            baseline_records[key] = record
        for seed in SEEDS:
            prediction_path = (
                COMPACT_RUN / "corrections" / "FNO2D" / f"fold_{fold_number:02d}" /
                f"seed_{seed}" / "validation_predictions.npz"
            )
            for key, record in _records(prediction_path).items():
                if key in neural_records[seed]:
                    raise ValueError(f"compact FNO2D case appears in multiple folds: {key}")
                neural_records[seed][key] = record

    if set(baseline_records) != set(expected):
        raise ValueError("POD/Ridge held-out records do not cover the registered training cases")
    if any(set(records) != set(expected) for records in neural_records.values()):
        raise ValueError("compact FNO2D held-out records do not cover the registered training cases")

    ordered_keys = sorted(expected)
    truth_rows, baseline_rows, groups, seeds = [], [], [], {seed: [] for seed in SEEDS}
    for key in ordered_keys:
        source_index = expected[key]
        expected_truth = np.asarray(data["fields"][source_index], dtype=np.float64)
        baseline = baseline_records[key]
        if not np.array_equal(baseline["truth"], expected_truth):
            raise ValueError(f"POD/Ridge truth differs from the registered archive: {key}")
        truth_rows.append(expected_truth)
        baseline_rows.append(baseline["prediction"])
        groups.append(baseline["parameter_group"])
        for seed in SEEDS:
            record = neural_records[seed][key]
            if not np.array_equal(record["truth"], expected_truth):
                raise ValueError(f"compact FNO2D truth differs from the registered archive: {key}")
            if record["parameter_group"] != baseline["parameter_group"]:
                raise ValueError(f"parameter-group label differs across matched predictions: {key}")
            seeds[seed].append(record["prediction"])

    truth = np.stack(truth_rows)
    base_prediction = np.stack(baseline_rows)
    prediction_by_seed = {seed: np.stack(rows) for seed, rows in seeds.items()}
    if np.max(np.abs(base_prediction[:, :, 0, :] - truth[:, :, 0, :])) != 0.0:
        raise ValueError("POD/Ridge entry-field baseline contract failed")
    for seed, prediction in prediction_by_seed.items():
        if np.max(np.abs(prediction[:, :, 0, :] - truth[:, :, 0, :])) != 0.0:
            raise ValueError(f"compact FNO2D entry-field contract failed for seed {seed}")
    return folds, truth, prediction_by_seed, np.asarray(groups, dtype=np.int64), base_prediction


def _analyze() -> dict[str, Any]:
    data = data_source._load_training_only()
    screen_protocol = json.loads((COMPACT_RUN / "protocol.json").read_text(encoding="utf-8"))
    screen_summary = json.loads((COMPACT_RUN / "summary.json").read_text(encoding="utf-8"))
    screen_verification = json.loads((COMPACT_RUN / "verification.json").read_text(encoding="utf-8"))
    if screen_verification.get("status") != "verified_pod_ridge_compact_fno_residual_followup":
        raise ValueError("compact FNO2D screen has not passed independent verification")
    if screen_protocol["data_contract"]["training_fields_sha256"] != data["training_fields_sha256"]:
        raise ValueError("compact FNO2D screen uses different training fields")
    if screen_verification.get("official_test_labels_loaded") is not False or screen_verification.get("fresh_solver_calls") != 0:
        raise ValueError("compact FNO2D screen violates the data or solver contract")

    folds, truth, prediction_by_seed, groups, base_prediction = _load_predictions(data)
    cycles = np.asarray([key[1] for key in sorted({
        (str(data["case_hashes"][index]), int(data["cycles"][index]), int(data["stages"][index]))
        for index in range(len(data["fields"]))
    })], dtype=np.int64)
    stages = np.asarray([key[2] for key in sorted({
        (str(data["case_hashes"][index]), int(data["cycles"][index]), int(data["stages"][index]))
        for index in range(len(data["fields"]))
    })], dtype=np.int64)
    if len(cycles) != len(truth) or len(stages) != len(truth):
        raise ValueError("metadata ordering does not match the sorted out-of-fold predictions")

    time_values = np.linspace(0.0, 1.0, truth.shape[2])
    radial_values = np.linspace(0.0, 1.0, truth.shape[3])
    time_bands = {
        "entry": np.flatnonzero(time_values == 0.0),
        "early_post_entry_0_to_0_2": np.flatnonzero((time_values > 0.0) & (time_values <= 0.2)),
        "middle_0_2_to_0_6": np.flatnonzero((time_values > 0.2) & (time_values <= 0.6)),
        "late_0_6_to_1": np.flatnonzero(time_values > 0.6),
    }
    radial_bands = {
        "inner_0_to_1_3": np.flatnonzero(radial_values <= 1.0 / 3.0),
        "middle_1_3_to_2_3": np.flatnonzero((radial_values > 1.0 / 3.0) & (radial_values <= 2.0 / 3.0)),
        "outer_2_3_to_1": np.flatnonzero(radial_values > 2.0 / 3.0),
    }

    rows_all = np.ones(len(truth), dtype=bool)
    all_field = _metric_partition(prediction_by_seed, base_prediction, truth, rows_all)
    summary_field = screen_summary["compact_fno2d"]["pooled_oof_mean_sd_across_seeds"]["field_rmse_K"]["mean"]
    if not np.isclose(all_field["compact_fno2d_mean_rmse_K"], summary_field, rtol=0.0, atol=1e-12):
        raise ValueError("localized all-field score does not match the verified screen summary")

    by_channel = {
        CHANNELS[channel]: _metric_partition(prediction_by_seed, base_prediction, truth, rows_all, channel=channel)
        for channel in CHANNELS
    }
    by_stage_cycle = {}
    for cycle in (1, 2):
        for stage in (2, 4):
            rows = (cycles == cycle) & (stages == stage)
            by_stage_cycle[f"cycle_{cycle}_stage_{stage}"] = {
                "record_count": int(rows.sum()),
                "by_channel": {
                    CHANNELS[channel]: _metric_partition(prediction_by_seed, base_prediction, truth, rows, channel=channel)
                    for channel in CHANNELS
                },
            }
    by_time = {
        name: {
            "time_index_range": [int(indices[0]), int(indices[-1])],
            "normalized_time_range": [float(time_values[indices[0]]), float(time_values[indices[-1]])],
            "by_channel": {
                CHANNELS[channel]: _metric_partition(
                    prediction_by_seed, base_prediction, truth, rows_all,
                    channel=channel, time_indices=indices,
                )
                for channel in CHANNELS
            },
        }
        for name, indices in time_bands.items()
    }
    by_radial_band = {
        name: {
            "radial_index_range": [int(indices[0]), int(indices[-1])],
            "normalized_radius_range": [float(radial_values[indices[0]]), float(radial_values[indices[-1]])],
            "by_channel": {
                CHANNELS[channel]: _metric_partition(
                    prediction_by_seed, base_prediction, truth, rows_all,
                    channel=channel, radial_indices=indices,
                )
                for channel in CHANNELS
            },
        }
        for name, indices in radial_bands.items()
    }
    by_parameter_time_channel = {}
    for parameter_group in (1, 2):
        rows = groups == parameter_group
        by_parameter_time_channel[f"Parameter {parameter_group}"] = {
            name: {
                CHANNELS[channel]: _metric_partition(
                    prediction_by_seed, base_prediction, truth, rows,
                    channel=channel, time_indices=indices,
                )
                for channel in CHANNELS
            }
            for name, indices in time_bands.items() if name != "entry"
        }

    return {
        "status": "completed_pod_ridge_compact_fno_error_localization",
        "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "compact_screen_protocol_sha256": compact_source.base._sha256_file(COMPACT_RUN / "protocol.json"),
        "compact_screen_summary_sha256": compact_source.base._sha256_file(COMPACT_RUN / "summary.json"),
        "compact_screen_verification_sha256": compact_source.base._sha256_file(COMPACT_RUN / "verification.json"),
        "fold_count": len(folds),
        "held_out_record_count": len(truth),
        "held_out_case_count": len({key[0] for key in {
            (str(data["case_hashes"][index]), int(data["cycles"][index]), int(data["stages"][index]))
            for index in range(len(data["fields"]))
        }}),
        "seeds": list(SEEDS),
        "channels": list(CHANNELS.values()),
        "partition_definition": {
            "time": "normalized grid time in (0, 0.2], (0.2, 0.6] and (0.6, 1], plus the exact entry point",
            "radial": "normalized radial coordinate in [0, 1/3], (1/3, 2/3] and (2/3, 1]",
            "stage_cycle": "archived Stage 2/Stage 4 crossed with Cycle 1/Cycle 2",
            "parameter_groups": ["Parameter 1", "Parameter 2"],
        },
        "official_test_labels_loaded": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "entry_max_abs_error_K": float(max(
            np.max(np.abs(base_prediction[:, :, 0, :] - truth[:, :, 0, :])),
            *(np.max(np.abs(prediction[:, :, 0, :] - truth[:, :, 0, :])) for prediction in prediction_by_seed.values()),
        )),
        "overall_field": all_field,
        "by_channel": by_channel,
        "by_stage_cycle": by_stage_cycle,
        "by_time": by_time,
        "by_radial_band": by_radial_band,
        "by_parameter_time_channel": by_parameter_time_channel,
        "interpretation_boundary": "Descriptive localization on the same historical case-grouped out-of-fold cohort; not an independent test or model-selection result.",
    }


def _protocol(output: Path) -> dict[str, Any]:
    return {
        "status": "prepared_pod_ridge_compact_fno_error_localization",
        "purpose": "Locate where compact FNO2D residual predictions change matched POD/Ridge errors without fitting a model.",
        "input_protocol_sha256": compact_source.base._sha256_file(COMPACT_RUN / "protocol.json"),
        "input_summary_sha256": compact_source.base._sha256_file(COMPACT_RUN / "summary.json"),
        "input_verification_sha256": compact_source.base._sha256_file(COMPACT_RUN / "verification.json"),
        "analysis_source_sha256": compact_source.base._sha256_file(Path(__file__).resolve()),
        "data_contract": {
            "official_test_labels_loaded": False,
            "fresh_training_calls": 0,
            "fresh_solver_calls": 0,
            "group_labels": ["Parameter 1", "Parameter 2"],
        },
        "output_path": output.relative_to(ROOT).as_posix(),
    }


def run(output: Path) -> dict[str, Any]:
    output = Path(output).resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("study output must remain inside the repository") from error
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    result = _analyze()
    protocol = _protocol(output)
    output.mkdir(parents=True, exist_ok=False)
    compact_source.base._write_json(output / "protocol.json", protocol)
    compact_source.base._write_json(output / "summary.json", result)
    verification = verify(output, persist=True)
    return {"status": result["status"], "output": str(output), "entry_max_abs_error_K": result["entry_max_abs_error_K"], "verified": verification["recomputed_summary_matches"]}


def verify(output: Path, *, persist: bool) -> dict[str, Any]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if protocol["analysis_source_sha256"] != compact_source.base._sha256_file(Path(__file__).resolve()):
        raise ValueError("localization analysis source changed after execution")
    for key, file_name in (
        ("input_protocol_sha256", "protocol.json"),
        ("input_summary_sha256", "summary.json"),
        ("input_verification_sha256", "verification.json"),
    ):
        source_file = COMPACT_RUN / file_name
        if protocol[key] != compact_source.base._sha256_file(source_file):
            raise ValueError(f"compact FNO2D input evidence changed: {file_name}")
    recomputed = _analyze()
    if recomputed != summary:
        raise ValueError("localized metrics do not reproduce from saved out-of-fold predictions")
    verification = {
        "status": "verified_pod_ridge_compact_fno_error_localization",
        "analysis_source_sha256": protocol["analysis_source_sha256"],
        "summary_sha256": compact_source.base._sha256_file(output / "summary.json"),
        "recomputed_summary_matches": True,
        "held_out_record_count": summary["held_out_record_count"],
        "official_test_labels_loaded": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    if persist:
        compact_source.base._write_json(output / "verification.json", verification)
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        result = verify(args.output, persist=False)
    else:
        result = run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

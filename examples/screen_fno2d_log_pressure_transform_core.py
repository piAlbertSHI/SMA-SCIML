"""Exploratory, seed-paired FNO2D screen for a log-pressure input transform.

This is a post-hoc training-role development screen. It reuses one seed from
the verified six-fold FNO2D study and never opens calibration or test fields.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from examples import fno2d_training_role_case_cv as fno
from examples.operator_training_cohort_case_cv import _folds, _load_training_only


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "evidence/local_studies/fno2d_training_role_case_cv_20261202_r1"
INPUT_AUDIT = ROOT / "evidence/local_studies/fno2d_parameter2_input_range_20261202_r2"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_log_pressure_screen_20261202_r1"
SEED = fno.SEEDS[0]
PRESSURE_FEATURE_INDEX = 6
PRESSURE_SCALE_PA = 1_000_000.0


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _fold_view(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return fno._fold_view(folds)


def _references(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_protocol_path = BASELINE / "protocol.json"
    baseline_summary_path = BASELINE / "summary.json"
    baseline_verification_path = BASELINE / "verification.json"
    baseline_protocol = _read_json(baseline_protocol_path)
    baseline_summary = _read_json(baseline_summary_path)
    baseline_verification = _read_json(baseline_verification_path)
    if baseline_verification.get("status") != "verified_training_role_fno2d_case_cv":
        raise ValueError("the matched raw-pressure FNO2D baseline is not independently verified")
    if baseline_verification.get("verified_checkpoints") != 18:
        raise ValueError("the matched raw-pressure FNO2D baseline has an incomplete replay count")
    if baseline_verification.get("calibration_and_test_fields_read") is not False:
        raise ValueError("the matched baseline reports calibration or test field access")
    if baseline_verification.get("fresh_solver_calls") != 0:
        raise ValueError("the matched baseline reports a physical solver call")
    if baseline_verification.get("artifact_hashes_match") is not True:
        raise ValueError("the matched baseline artifact hashes were not verified")
    if baseline_protocol.get("data_contract", {}).get("dataset_source_content_sha256") != data[
        "dataset_source_content_sha256"
    ]:
        raise ValueError("the baseline and current training-role data hashes differ")
    if baseline_protocol.get("fold_assignment") != _fold_view(folds):
        raise ValueError("the baseline and current fold assignments differ")

    input_protocol_path = INPUT_AUDIT / "protocol.json"
    input_verification_path = INPUT_AUDIT / "verification.json"
    input_protocol = _read_json(input_protocol_path)
    input_verification = _read_json(input_verification_path)
    if input_verification.get("status") != "verified_training_role_static_input_range_audit":
        raise ValueError("the source static-input range audit is not independently verified")
    if input_protocol.get("source", {}).get("dataset_source_content_sha256") != data[
        "dataset_source_content_sha256"
    ]:
        raise ValueError("the static-input audit and FNO2D data hashes differ")
    feature_order = input_protocol.get("source", {}).get("control_feature_order_in_model")
    if feature_order != [
        "radius_m",
        "thickness_m",
        "pressure_Pa",
        "flush_volume_target_ratio",
        "exchange_duration_s",
        "cycle_count",
    ]:
        raise ValueError("the audited static-control feature order changed")

    baseline_metrics: dict[int, dict[str, Any]] = {}
    for fold in folds:
        metrics_path = (
            BASELINE
            / "neural"
            / "fno2d"
            / f"fold_{fold['fold']:02d}"
            / f"seed_{SEED}"
            / "metrics.json"
        )
        metrics = _read_json(metrics_path)
        if metrics.get("fold") != fold["fold"] or metrics.get("seed") != SEED:
            raise ValueError(f"matched-seed baseline metadata mismatch in fold {fold['fold']}")
        if metrics.get("updates") != fno.UPDATES:
            raise ValueError(f"matched-seed baseline update count mismatch in fold {fold['fold']}")
        if metrics.get("training_case_hashes") != fold["training_case_hashes"]:
            raise ValueError(f"matched-seed baseline training cases mismatch in fold {fold['fold']}")
        baseline_metrics[fold["fold"]] = metrics

    return {
        "baseline_protocol": baseline_protocol,
        "baseline_summary": baseline_summary,
        "baseline_verification": baseline_verification,
        "baseline_protocol_sha256": fno._sha256_file(baseline_protocol_path),
        "baseline_summary_sha256": fno._sha256_file(baseline_summary_path),
        "baseline_verification_sha256": fno._sha256_file(baseline_verification_path),
        "baseline_metrics": baseline_metrics,
        "input_protocol": input_protocol,
        "input_protocol_sha256": fno._sha256_file(input_protocol_path),
        "input_verification_sha256": fno._sha256_file(input_verification_path),
    }


def _transform_data(data: dict[str, Any]) -> dict[str, Any]:
    transformed = dict(data)
    conditions = np.asarray(data["conditions"], dtype=np.float64).copy()
    pressure_pa = conditions[:, PRESSURE_FEATURE_INDEX]
    if not np.isfinite(pressure_pa).all() or np.any(pressure_pa <= 0.0):
        raise ValueError("pressure must be finite and positive before the log transform")
    conditions[:, PRESSURE_FEATURE_INDEX] = np.log(pressure_pa / PRESSURE_SCALE_PA)
    transformed["conditions"] = conditions
    return transformed


def _protocol(
    data: dict[str, Any], folds: list[dict[str, Any]], output: Path, references: dict[str, Any]
) -> dict[str, Any]:
    baseline_metrics = references["baseline_metrics"]
    expected_seconds = float(sum(float(baseline_metrics[fold["fold"]]["training_seconds"]) for fold in folds))
    return {
        "status": "prepared_fno2d_log_pressure_training_role_screen",
        "purpose": (
            "Exploratory, seed-paired test of log pressure input scaling after a post-hoc static-range diagnosis; "
            "not an independent model selection or promotion study."
        ),
        "data_contract": {
            "dataset_source_content_sha256": data["dataset_source_content_sha256"],
            "dataset_file_sha256": data["dataset_file_sha256"],
            "split_protocol_sha256": data["split_protocol_sha256"],
            "training_role_case_count": data["training_case_count"],
            "training_field_record_count": data["training_field_count"],
            "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
            "calibration_and_test_fields_read": False,
            "fresh_solver_calls": 0,
        },
        "reference_studies": {
            "raw_pressure_fno2d": {
                "path": BASELINE.relative_to(ROOT).as_posix(),
                "protocol_sha256": references["baseline_protocol_sha256"],
                "summary_sha256": references["baseline_summary_sha256"],
                "verification_sha256": references["baseline_verification_sha256"],
                "verification_status": references["baseline_verification"]["status"],
                "paired_seed": SEED,
            },
            "static_input_range_audit": {
                "path": INPUT_AUDIT.relative_to(ROOT).as_posix(),
                "protocol_sha256": references["input_protocol_sha256"],
                "verification_sha256": references["input_verification_sha256"],
            },
        },
        "fold_assignment": _fold_view(folds),
        "feature_transform": {
            "public_label": "pressure_Pa",
            "condition_feature_index_zero_based": PRESSURE_FEATURE_INDEX,
            "transform": "natural logarithm of pressure divided by 1 MPa",
            "applied_before": "fold-local training-mean and population-standard-deviation scaling",
            "other_features_changed": False,
        },
        "evaluation": {
            "design": "same six complete-condition folds as the verified raw-pressure FNO2D baseline",
            "training_validation_case_overlap": False,
            "fit_role": "the frozen 37-condition training role only",
            "calibration_and_test_replayed": False,
            "paired_seed": SEED,
            "primary_metric": "pooled out-of-fold full-field RMSE across both fields and all grid cells",
            "promotion_permitted": False,
            "interpretation_boundary": (
                "The transform hypothesis followed inspection of the saved OOF errors. Results on these reused folds "
                "are post-hoc exploratory and cannot establish unbiased improvement or external generalization."
            ),
        },
        "model_and_training": {
            "family": "the verified 93,762-parameter space-time FNO2D",
            "configuration": fno.asdict(fno.CONFIG),
            "seed": SEED,
            "fold_count": len(folds),
            "fit_count": len(folds),
            "updates_per_fit": fno.UPDATES,
            "optimizer": "AdamW",
            "learning_rate": fno.LEARNING_RATE,
            "weight_decay": fno.WEIGHT_DECAY,
            "gradient_clip_norm": fno.GRADIENT_CLIP,
            "dtype": "CPU float64",
            "estimated_training_minutes_from_paired_baseline": expected_seconds / 60.0,
        },
        "source_sha256": {
            "runner": fno._sha256_file(Path(__file__).resolve()),
            "fno2d_model": fno._sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
            "baseline_runner": fno._sha256_file(ROOT / "examples/fno2d_training_role_case_cv.py"),
            "cohort_operator_runner": fno._sha256_file(ROOT / "examples/operator_training_cohort_case_cv.py"),
        },
        "output_path": output.relative_to(ROOT).as_posix(),
        "selection_rule": "Do not promote or tune further from this post-hoc one-seed screen; confirm with a newly frozen cohort first.",
    }


def _preflight(output: Path) -> dict[str, Any]:
    output = output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("screen output must remain inside the repository workspace") from error
    if output.exists():
        raise FileExistsError(f"preserve previous evidence; choose a new output directory: {output}")
    data = _load_training_only()
    folds = _folds(data)
    references = _references(data, folds)
    if data["calibration_test_fields_read"] or data["solver_calls"] != 0:
        raise ValueError("the training-only loader violated the sealed-role or no-solver contract")
    if (len(folds), len(fno.SEEDS), fno.UPDATES) != (6, 3, 150):
        raise ValueError("the verified six-fold baseline configuration changed")
    if data["conditions"].shape[1] != fno.CONFIG.condition_dim:
        raise ValueError("the FNO2D condition-feature width changed")
    transformed = _transform_data(data)
    if not np.isfinite(transformed["conditions"]).all():
        raise ValueError("the transformed condition matrix contains non-finite values")
    estimated_seconds = sum(
        float(references["baseline_metrics"][fold["fold"]]["training_seconds"])
        for fold in folds
    )
    protocol = _protocol(data, folds, output, references)
    return {
        "status": "passed_fno2d_log_pressure_screen_preflight",
        "output": str(output),
        "training_cases": data["training_case_count"],
        "training_field_records": data["training_field_count"],
        "fold_count": len(folds),
        "fit_count": len(folds),
        "paired_seed": SEED,
        "updates_per_fit": fno.UPDATES,
        "estimated_training_minutes": estimated_seconds / 60.0,
        "estimated_training_seconds": estimated_seconds,
        "pressure_feature_index_zero_based": PRESSURE_FEATURE_INDEX,
        "transformed_pressure_finite_and_positive_source": True,
        "baseline_verification": references["baseline_verification"]["status"],
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "promotion_permitted": protocol["evaluation"]["promotion_permitted"],
    }


def _artifact_hashes(output: Path) -> dict[str, str]:
    paths = sorted(
        path
        for path in output.rglob("*")
        if path.is_file() and path.name not in {"summary.json", "verification.json"}
    )
    return {path.relative_to(output).as_posix(): fno._sha256_file(path) for path in paths}


def _collect_scores(output: Path, data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    transformed_predictions = []
    baseline_predictions = []
    truths = []
    groups = []
    hashes = []
    stages = []
    for fold in folds:
        transformed_path = (
            output / "neural" / "fno2d" / f"fold_{fold['fold']:02d}" / f"seed_{SEED}" / "validation_predictions.npz"
        )
        baseline_path = (
            BASELINE / "neural" / "fno2d" / f"fold_{fold['fold']:02d}" / f"seed_{SEED}" / "validation_predictions.npz"
        )
        with np.load(transformed_path, allow_pickle=False) as new, np.load(
            baseline_path, allow_pickle=False
        ) as base:
            for key in ("truth", "parameter_group", "case_sha256", "stage"):
                if not np.array_equal(new[key], base[key]):
                    raise ValueError(f"transformed and baseline validation records differ in fold {fold['fold']}: {key}")
            if not np.array_equal(new["truth"], data["fields"][fold["validation_rows"]]):
                raise ValueError(f"validation targets differ from the training-role archive in fold {fold['fold']}")
            transformed_predictions.append(new["prediction"])
            baseline_predictions.append(base["prediction"])
            truths.append(new["truth"])
            groups.append(new["parameter_group"])
            hashes.append(new["case_sha256"].astype(str))
            stages.append(new["stage"])

    truth = np.concatenate(truths, axis=0)
    group = np.concatenate(groups, axis=0)
    case_hash = np.concatenate(hashes, axis=0)
    stage = np.concatenate(stages, axis=0)
    transformed_score = fno._score_full(
        np.concatenate(transformed_predictions, axis=0), truth, group, case_hash, stage
    )
    baseline_score = fno._score_full(
        np.concatenate(baseline_predictions, axis=0), truth, group, case_hash, stage
    )
    compare_metrics = ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
    delta = {
        metric: {
            "transformed_minus_raw_K": float(transformed_score[metric] - baseline_score[metric]),
            "relative_change_percent": float(
                100.0 * (transformed_score[metric] - baseline_score[metric]) / baseline_score[metric]
            ),
        }
        for metric in compare_metrics
    }
    by_parameter_delta = {}
    for parameter_group in ("1", "2"):
        by_parameter_delta[parameter_group] = {
            metric: {
                "transformed_minus_raw_K": float(
                    transformed_score["by_parameter"][parameter_group][metric]
                    - baseline_score["by_parameter"][parameter_group][metric]
                ),
                "relative_change_percent": float(
                    100.0
                    * (
                        transformed_score["by_parameter"][parameter_group][metric]
                        - baseline_score["by_parameter"][parameter_group][metric]
                    )
                    / baseline_score["by_parameter"][parameter_group][metric]
                ),
            }
            for metric in compare_metrics
        }
    parameter_2_case_deltas = []
    for case_sha256 in sorted(
        key for key, value in transformed_score["by_case"].items() if value["parameter_group"] == 2
    ):
        row = {
            "case_sha256": case_sha256,
            "raw_pressure_seed_oof": baseline_score["by_case"][case_sha256],
            "log_pressure_seed_oof": transformed_score["by_case"][case_sha256],
        }
        for metric in compare_metrics:
            before = float(row["raw_pressure_seed_oof"][metric])
            after = float(row["log_pressure_seed_oof"][metric])
            row.setdefault("delta", {})[metric] = {
                "transformed_minus_raw_K": after - before,
                "relative_change_percent": 100.0 * (after - before) / before,
            }
        parameter_2_case_deltas.append(row)
    return {
        "status": "completed_fno2d_log_pressure_training_role_screen",
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "training_case_count": data["training_case_count"],
        "training_field_record_count": data["training_field_count"],
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "fold_count": len(folds),
        "seed": SEED,
        "fit_count": len(folds),
        "updates_per_fit": fno.UPDATES,
        "total_updates": len(folds) * fno.UPDATES,
        "transformed_log_pressure_oof": transformed_score,
        "raw_pressure_matched_seed_oof": baseline_score,
        "paired_seed_delta": delta,
        "paired_seed_delta_by_parameter_group": by_parameter_delta,
        "paired_seed_parameter_2_case_deltas": parameter_2_case_deltas,
        "training_seconds_by_fold": [
            float(
                _read_json(
                    output
                    / "neural"
                    / "fno2d"
                    / f"fold_{fold['fold']:02d}"
                    / f"seed_{SEED}"
                    / "metrics.json"
                )["training_seconds"]
            )
            for fold in folds
        ],
        "promotion_decision": "No promotion; exploratory post-hoc one-seed screen only.",
        "artifact_sha256": _artifact_hashes(output),
    }


def _verify_existing(output: Path, *, persist: bool) -> dict[str, Any]:
    output = output.resolve()
    protocol_path = output / "protocol.json"
    summary_path = output / "summary.json"
    protocol = _read_json(protocol_path)
    summary = _read_json(summary_path)
    protocol_sha256 = fno._sha256_file(protocol_path)
    if protocol.get("status") != "prepared_fno2d_log_pressure_training_role_screen":
        raise ValueError("unexpected log-pressure screen protocol status")
    expected_sources = {
        "runner": fno._sha256_file(Path(__file__).resolve()),
        "fno2d_model": fno._sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
        "baseline_runner": fno._sha256_file(ROOT / "examples/fno2d_training_role_case_cv.py"),
        "cohort_operator_runner": fno._sha256_file(ROOT / "examples/operator_training_cohort_case_cv.py"),
    }
    if protocol.get("source_sha256") != expected_sources:
        raise ValueError("a source hash changed after the log-pressure protocol was frozen")

    data = _load_training_only()
    folds = _folds(data)
    references = _references(data, folds)
    transformed = _transform_data(data)
    if protocol.get("fold_assignment") != _fold_view(folds):
        raise ValueError("log-pressure folds differ from the verified raw-pressure baseline")
    if protocol.get("data_contract", {}).get("dataset_file_sha256") != data["dataset_file_sha256"]:
        raise ValueError("training-role dataset file hashes changed after the screen")
    if protocol.get("reference_studies", {}).get("raw_pressure_fno2d", {}).get("protocol_sha256") != references[
        "baseline_protocol_sha256"
    ]:
        raise ValueError("the matched raw-pressure baseline protocol changed")
    if protocol.get("reference_studies", {}).get("static_input_range_audit", {}).get("protocol_sha256") != references[
        "input_protocol_sha256"
    ]:
        raise ValueError("the source static-input protocol changed")

    times = torch.linspace(0.0, 1.0, fno.TIME_POINTS, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, fno.SPACE_POINTS, dtype=torch.float64)
    max_replay_difference = 0.0
    checkpoint_count = 0
    with torch.no_grad():
        for fold in folds:
            training_rows = fold["training_rows"]
            validation_rows = fold["validation_rows"]
            scales = fno._scalers(
                transformed["initial"][training_rows],
                transformed["initial"][validation_rows],
                transformed["conditions"][training_rows],
                transformed["conditions"][validation_rows],
                transformed["fields"][training_rows],
            )
            branch_dir = (
                output
                / "neural"
                / "fno2d"
                / f"fold_{fold['fold']:02d}"
                / f"seed_{SEED}"
            )
            metrics = _read_json(branch_dir / "metrics.json")
            if metrics.get("protocol_sha256") != protocol_sha256:
                raise ValueError(f"protocol hash mismatch in fold {fold['fold']}")
            if metrics.get("seed") != SEED or metrics.get("fold") != fold["fold"]:
                raise ValueError(f"seed/fold metadata mismatch in fold {fold['fold']}")
            if metrics.get("updates") != fno.UPDATES or metrics.get("training_case_hashes") != fold[
                "training_case_hashes"
            ]:
                raise ValueError(f"training manifest mismatch in fold {fold['fold']}")

            payload = torch.load(branch_dir / "model.pt", map_location="cpu", weights_only=True)
            if payload.get("config") != fno.asdict(fno.CONFIG):
                raise ValueError(f"model configuration mismatch in fold {fold['fold']}")
            if payload.get("seed") != SEED or payload.get("fold") != fold["fold"]:
                raise ValueError(f"checkpoint identity mismatch in fold {fold['fold']}")
            if payload.get("updates") != fno.UPDATES:
                raise ValueError(f"checkpoint update count mismatch in fold {fold['fold']}")
            if payload.get("training_case_hashes") != fold["training_case_hashes"]:
                raise ValueError(f"checkpoint training cases mismatch in fold {fold['fold']}")
            for key in ("condition_mean", "condition_scale", "entry_mean", "entry_scale", "target_scale"):
                if not np.array_equal(payload[key].detach().cpu().numpy(), scales[key]):
                    raise ValueError(f"fold-local scaler mismatch for {key} in fold {fold['fold']}")

            history = _read_json(branch_dir / "training_history.json")
            if len(history) != fno.UPDATES or [int(row["update"]) for row in history] != list(
                range(1, fno.UPDATES + 1)
            ):
                raise ValueError(f"training history mismatch in fold {fold['fold']}")
            if not all(
                math.isfinite(float(row["loss"]))
                and math.isfinite(float(row["gradient_norm_before_clip"]))
                for row in history
            ):
                raise ValueError(f"non-finite training record in fold {fold['fold']}")
            training_state = torch.load(
                branch_dir / "training_state.pt", map_location="cpu", weights_only=True
            )
            if training_state.get("updates_completed") != fno.UPDATES:
                raise ValueError(f"optimizer state update count mismatch in fold {fold['fold']}")

            model = fno.SpaceTimeFNO2d(fno.CONFIG)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            normalized_initial = fno._tensor64(scales["normalized_validation_initial"])
            normalized_conditions = fno._tensor64(scales["normalized_validation_conditions"])
            predicted_normalized = model(
                normalized_initial,
                normalized_conditions,
                times=times,
                positions=positions,
            )
            prediction = fno._physical_prediction(
                predicted_normalized,
                normalized_initial,
                transformed["initial"][validation_rows],
                scales["target_scale"],
            )
            with np.load(branch_dir / "validation_predictions.npz", allow_pickle=False) as saved:
                if not np.array_equal(saved["truth"], transformed["fields"][validation_rows]):
                    raise ValueError(f"validation targets mismatch in fold {fold['fold']}")
                if not np.array_equal(saved["parameter_group"], transformed["parameter_groups"][validation_rows]):
                    raise ValueError(f"validation group labels mismatch in fold {fold['fold']}")
                if not np.array_equal(saved["case_sha256"].astype(str), np.asarray(transformed["case_hashes"], dtype="U64")[validation_rows]):
                    raise ValueError(f"validation case labels mismatch in fold {fold['fold']}")
                if not np.array_equal(saved["stage"], transformed["stages"][validation_rows]):
                    raise ValueError(f"validation stage labels mismatch in fold {fold['fold']}")
                replay_difference = float(np.max(np.abs(prediction - saved["prediction"])))
            max_replay_difference = max(max_replay_difference, replay_difference)
            if replay_difference > fno.REPLAY_TOLERANCE:
                raise ValueError(f"checkpoint replay mismatch in fold {fold['fold']}")
            if float(np.max(np.abs(prediction[:, :, 0, :] - transformed["initial"][validation_rows]))) != 0.0:
                raise ValueError(f"hard entry gate failed in fold {fold['fold']}")
            recomputed = fno._score_full(
                prediction,
                transformed["fields"][validation_rows],
                transformed["parameter_groups"][validation_rows],
                np.asarray(transformed["case_hashes"], dtype="U64")[validation_rows],
                transformed["stages"][validation_rows],
            )
            if recomputed != metrics.get("validation"):
                raise ValueError(f"fold OOF score mismatch in fold {fold['fold']}")
            checkpoint_count += 1

    if checkpoint_count != len(folds):
        raise ValueError("not all log-pressure checkpoints were replayed")
    recomputed_summary = _collect_scores(output, data, folds)
    actual_summary = {
        key: value
        for key, value in summary.items()
        if key not in {"preflight", "training_wall_seconds"}
    }
    if recomputed_summary != actual_summary:
        raise ValueError("the log-pressure summary does not replay from saved predictions")
    if not math.isfinite(float(summary.get("training_wall_seconds", float("nan")))) or float(
        summary["training_wall_seconds"]
    ) <= 0.0:
        raise ValueError("the recorded training wall time is not finite and positive")
    if _artifact_hashes(output) != summary.get("artifact_sha256"):
        raise ValueError("the log-pressure artifact inventory hash differs from the saved summary")

    verification = {
        "status": "verified_fno2d_log_pressure_training_role_screen",
        "protocol_sha256": protocol_sha256,
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "verified_checkpoints": checkpoint_count,
        "maximum_replay_difference": max_replay_difference,
        "replay_tolerance": fno.REPLAY_TOLERANCE,
        "exact_entry_gate_max_error_K": 0.0,
        "pooled_oof_metrics_recomputed": True,
        "artifact_hashes_match": True,
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
        "promotion_permitted": False,
        "posthoc_interpretation_only": True,
    }
    if persist:
        fno._write_json(output / "verification.json", verification)
    return verification


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    preflight = _preflight(output)
    data = _load_training_only()
    folds = _folds(data)
    references = _references(data, folds)
    transformed = _transform_data(data)
    protocol = _protocol(data, folds, output, references)
    output.mkdir(parents=True, exist_ok=False)
    fno._write_json(output / "protocol.json", protocol)
    protocol_sha256 = fno._sha256_file(output / "protocol.json")
    torch.set_num_threads(1)
    started = time.perf_counter()
    for fold in folds:
        fno._fit_one(
            seed=SEED,
            fold=fold,
            data=transformed,
            output=output,
            protocol_sha256=protocol_sha256,
        )
    wall_seconds = time.perf_counter() - started
    summary = _collect_scores(output, data, folds)
    summary["preflight"] = preflight
    summary["training_wall_seconds"] = wall_seconds
    fno._write_json(output / "summary.json", summary)
    verification = _verify_existing(output, persist=True)
    return {
        "summary": summary,
        "verification": verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.preflight and args.verify_only:
        parser.error("--preflight and --verify-only cannot be combined")
    if args.preflight:
        result = _preflight(args.output)
    elif args.verify_only:
        result = _verify_existing(args.output, persist=False)
    else:
        completed = run(args.output)
        summary = completed["summary"]
        result = {
            "status": completed["verification"]["status"],
            "output": str(args.output.resolve()),
            "training_wall_minutes": summary["training_wall_seconds"] / 60.0,
            "pooled_delta_percent": summary["paired_seed_delta"],
            "parameter_2_delta_percent": summary["paired_seed_delta_by_parameter_group"]["2"],
            "verified_checkpoints": completed["verification"]["verified_checkpoints"],
            "maximum_replay_difference": completed["verification"]["maximum_replay_difference"],
            "fresh_solver_calls": 0,
            "calibration_and_test_fields_read": False,
            "promotion_permitted": False,
        }
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

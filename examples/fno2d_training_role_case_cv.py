"""Matched six-fold FNO2D comparison on the frozen 37-condition training role.

The calibration and official test field arrays remain sealed. The fold design,
normalization, entry gate, optimizer and update budget match the training-role
MLP, DeepONet and Fourier-feature operator comparison. No solver is called.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from SciML.models.operators.fno2d import FNO2DConfig, SpaceTimeFNO2d
from examples.fno2d_case_cv import (
    GRADIENT_CLIP,
    LEARNING_RATE,
    REPLAY_TOLERANCE,
    SEEDS,
    UPDATES,
    WEIGHT_DECAY,
    _score,
    _sha256_file,
    _write_json,
)
from examples.operator_training_cohort_case_cv import (
    DEFAULT_OUTPUT as REFERENCE_OUTPUT,
    _folds,
    _load_training_only,
    _score_full,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_training_role_case_cv_20261202_r1"
PRIOR_FNO_OUTPUT = ROOT / "evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1"
MODEL_NAME = "fno2d"
TIME_POINTS = 50
SPACE_POINTS = 101
CONFIG = FNO2DConfig(
    width=16,
    modes_time=6,
    modes_space=10,
    layers=3,
    condition_dim=18,
    output_channels=2,
)


def _tensor64(value: np.ndarray | torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float64)


def _fold_view(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "fold": fold["fold"],
            "training_case_hashes": fold["training_case_hashes"],
            "validation_cases": fold["validation_cases"],
            "training_case_count": fold["training_case_count"],
            "validation_case_count": fold["validation_case_count"],
            "validation_parameter_group_counts": fold["validation_parameter_group_counts"],
        }
        for fold in folds
    ]


def _reference_evidence(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    protocol_path = REFERENCE_OUTPUT / "protocol.json"
    summary_path = REFERENCE_OUTPUT / "summary.json"
    verification_path = REFERENCE_OUTPUT / "verification.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("status") != "verified_training_role_operator_case_cv":
        raise ValueError("the six-fold operator reference is not independently verified")
    if verification.get("verified_neural_checkpoints") != 54 or verification.get("verified_POD_Ridge_folds") != 6:
        raise ValueError("the reference verification counts are incomplete")
    if verification.get("calibration_and_test_fields_read") is not False:
        raise ValueError("the reference records access to sealed calibration or test fields")
    if protocol.get("data_contract", {}).get("dataset_source_content_sha256") != data["dataset_source_content_sha256"]:
        raise ValueError("the reference dataset content hash differs from the current archive")
    if protocol.get("data_contract", {}).get("dataset_file_sha256") != data["dataset_file_sha256"]:
        raise ValueError("the reference dataset file hashes differ from the current archive")
    if protocol.get("fold_assignment") != _fold_view(folds):
        raise ValueError("the computed folds do not match the verified operator comparison")
    if _sha256_file(protocol_path) != verification.get("protocol_sha256"):
        raise ValueError("the reference protocol hash does not match its verification")
    if summary.get("fresh_solver_calls") != 0 or summary.get("calibration_and_test_fields_read") is not False:
        raise ValueError("the reference summary violates the existing-data study contract")
    return {
        "protocol": protocol,
        "summary": summary,
        "verification": verification,
        "protocol_sha256": _sha256_file(protocol_path),
        "summary_sha256": _sha256_file(summary_path),
        "verification_sha256": _sha256_file(verification_path),
    }


def _prior_runtime(current_folds: list[dict[str, Any]]) -> dict[str, float | int]:
    summary_path = PRIOR_FNO_OUTPUT / "summary.json"
    verification_path = PRIOR_FNO_OUTPUT / "verification.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed_normalized_fno2d_operator_parity":
        raise ValueError("the normalized FNO2D runtime reference is not complete")
    if verification.get("status") != "verified_normalized_fno2d_operator_parity":
        raise ValueError("the normalized FNO2D runtime reference is not verified")
    fit_paths = sorted(
        (PRIOR_FNO_OUTPUT / "neural" / "reference_spectral_entry_normalized").glob("fold_*/seed_*/metrics.json")
    )
    if len(fit_paths) != 12:
        raise ValueError(f"expected 12 prior FNO2D fits for runtime estimation, found {len(fit_paths)}")
    seconds = []
    for path in fit_paths:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics.get("updates") != UPDATES:
            raise ValueError(f"prior FNO2D update budget differs in {path}")
        seconds.append(float(metrics["training_seconds"]))
    prior_train_rows = 24
    current_train_rows = float(np.mean([len(fold["training_rows"]) for fold in current_folds]))
    current_fit_count = len(current_folds) * len(SEEDS)
    prior_total_seconds = float(sum(seconds))
    estimate = prior_total_seconds * (current_fit_count / len(seconds)) * (current_train_rows / prior_train_rows)
    return {
        "prior_fit_count": len(seconds),
        "prior_total_fit_seconds": prior_total_seconds,
        "prior_mean_fit_seconds": float(np.mean(seconds)),
        "prior_training_rows_per_fit": prior_train_rows,
        "current_mean_training_rows_per_fit": current_train_rows,
        "current_fit_count": current_fit_count,
        "estimated_current_fit_seconds": estimate,
        "estimated_current_fit_minutes": estimate / 60.0,
    }


def _scalers(
    train_initial: np.ndarray,
    validation_initial: np.ndarray,
    train_conditions: np.ndarray,
    validation_conditions: np.ndarray,
    train_fields: np.ndarray,
) -> dict[str, np.ndarray]:
    condition_mean = train_conditions.mean(axis=0)
    condition_scale = train_conditions.std(axis=0)
    condition_scale = np.where(condition_scale > 0.0, condition_scale, 1.0)
    entry_mean = train_initial.mean(axis=(0, 2), keepdims=True)
    entry_scale = train_initial.std(axis=(0, 2), keepdims=True)
    entry_scale = np.where(entry_scale > 1e-8, entry_scale, 1.0)
    target_scale = np.sqrt(
        np.mean(np.square(train_fields - train_initial[:, :, None, :]), axis=(0, 2, 3))
    ).clip(min=0.1)
    return {
        "condition_mean": condition_mean,
        "condition_scale": condition_scale,
        "entry_mean": entry_mean,
        "entry_scale": entry_scale,
        "normalized_train_initial": (train_initial - entry_mean) / entry_scale,
        "normalized_validation_initial": (validation_initial - entry_mean) / entry_scale,
        "normalized_train_conditions": (train_conditions - condition_mean) / condition_scale,
        "normalized_validation_conditions": (validation_conditions - condition_mean) / condition_scale,
        "target_scale": target_scale,
    }


def _physical_prediction(
    normalized_prediction: torch.Tensor,
    normalized_initial: torch.Tensor,
    physical_initial: np.ndarray,
    target_scale: np.ndarray,
) -> np.ndarray:
    normalized_correction = normalized_prediction - normalized_initial[:, :, None, :]
    return physical_initial[:, :, None, :] + normalized_correction.detach().cpu().numpy() * target_scale.reshape(1, 2, 1, 1)


def _protocol(data: dict[str, Any], folds: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    reference = _reference_evidence(data, folds)
    runtime = _prior_runtime(folds)
    return {
        "status": "prepared_training_role_fno2d_case_cv",
        "purpose": "Matched six-fold FNO2D comparison using only the frozen training role and the same case assignments as the verified WP4 operator screen.",
        "data_contract": {
            "dataset_source_content_sha256": data["dataset_source_content_sha256"],
            "dataset_file_sha256": data["dataset_file_sha256"],
            "split_protocol_sha256": data["split_protocol_sha256"],
            "original_role_counts": data["role_counts"],
            "training_case_count": data["training_case_count"],
            "training_field_count": data["training_field_count"],
            "training_parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
            "calibration_and_test_fields_read": False,
            "fresh_solver_calls": 0,
            "field_shape": list(data["fields"].shape[1:]),
            "fields_per_condition": 2,
        },
        "reference_study": {
            "path": REFERENCE_OUTPUT.relative_to(ROOT).as_posix(),
            "protocol_sha256": reference["protocol_sha256"],
            "summary_sha256": reference["summary_sha256"],
            "verification_sha256": reference["verification_sha256"],
            "verification_status": reference["verification"]["status"],
            "verified_neural_checkpoints": reference["verification"]["verified_neural_checkpoints"],
            "verified_POD_Ridge_folds": reference["verification"]["verified_POD_Ridge_folds"],
        },
        "fold_assignment": _fold_view(folds),
        "evaluation": {
            "design": "The same six complete-case folds as the MLP, DeepONet, Fourier-feature operator and POD/Ridge comparison.",
            "training_validation_case_overlap": False,
            "scaler_fit_role": "training conditions within each fold only",
            "primary_metric": "pooled out-of-fold full-field RMSE across both channels and the 50x101 grid",
            "entry_contract": "exact preservation of each observed stage-entry field at local time zero",
            "calibration_and_test_replayed": False,
            "promotion_permitted": False,
        },
        "input_and_objective_contract": {
            "condition_features": "18 existing WP4 features: two stage indicators, two parameter-group indicators, six geometry/operating controls and eight causal side-state values",
            "entry_field": "two-channel 101-node stage-entry field, standardized by fold training rows only",
            "output": "two-channel 50x101 space-time field with an exact gated stage-entry condition",
            "loss": "mean squared fold-normalized residual-field error, using the same entry gate, per-channel residual RMS and physical target fields as the matched neural candidates",
            "parameter_group_public_labels": ["Parameter 1", "Parameter 2"],
        },
        "model": {
            "family": "regular-grid space-time Fourier neural operator",
            "configuration": asdict(CONFIG),
            "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
        },
        "training": {
            "seeds": list(SEEDS),
            "updates_per_fit": UPDATES,
            "fit_count": len(folds) * len(SEEDS),
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip_norm": GRADIENT_CLIP,
            "batching": "full-batch training field records within each fold",
            "dtype": "CPU float64",
            "runtime_estimate": runtime,
        },
        "source_sha256": {
            "runner": _sha256_file(Path(__file__).resolve()),
            "fno2d_model": _sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
            "cohort_operator_runner": _sha256_file(ROOT / "examples/operator_training_cohort_case_cv.py"),
            "cohort_operator_protocol": reference["protocol_sha256"],
            "cohort_operator_verification": reference["verification_sha256"],
        },
        "output_path": output.relative_to(ROOT).as_posix(),
        "selection_rule": "Report FNO2D beside the existing candidates. The six-fold training-role comparison does not promote a default or establish independent generalization.",
    }


def _preflight(output: Path) -> dict[str, Any]:
    output = Path(output).resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("study output must remain inside the repository workspace") from error
    if output.exists():
        raise FileExistsError(f"use a new FNO2D training-role evidence directory: {output}")
    data = _load_training_only()
    folds = _folds(data)
    reference = _reference_evidence(data, folds)
    runtime = _prior_runtime(folds)
    if data["calibration_test_fields_read"] or data["solver_calls"] != 0:
        raise ValueError("training-only data loader violated the sealed-role or no-solver contract")
    if data["conditions"].shape[1] != CONFIG.condition_dim:
        raise ValueError("FNO2D condition width does not match the current training cohort")
    if len(folds) != 6 or len(SEEDS) != 3 or UPDATES != 150:
        raise ValueError("the approved six-fold, three-seed, 150-update budget changed")
    return {
        "status": "passed_training_role_fno2d_preflight",
        "output": str(output),
        "training_cases": data["training_case_count"],
        "training_field_records": data["training_field_count"],
        "training_rows_per_fold": [int(len(fold["training_rows"])) for fold in folds],
        "fold_count": len(folds),
        "folds_match_reference": True,
        "seeds": list(SEEDS),
        "updates_per_fit": UPDATES,
        "fit_count": len(folds) * len(SEEDS),
        "configuration": asdict(CONFIG),
        "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
        "runtime_estimate": runtime,
        "reference_verification": reference["verification"]["status"],
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
    }


def _fit_one(
    *,
    seed: int,
    fold: dict[str, Any],
    data: dict[str, Any],
    output: Path,
    protocol_sha256: str,
) -> dict[str, Any]:
    train_rows = fold["training_rows"]
    validation_rows = fold["validation_rows"]
    train_fields = data["fields"][train_rows]
    train_initial = data["initial"][train_rows]
    validation_initial = data["initial"][validation_rows]
    scales = _scalers(
        train_initial,
        validation_initial,
        data["conditions"][train_rows],
        data["conditions"][validation_rows],
        train_fields,
    )
    train_initial_tensor = _tensor64(scales["normalized_train_initial"])
    validation_initial_tensor = _tensor64(scales["normalized_validation_initial"])
    train_condition_tensor = _tensor64(scales["normalized_train_conditions"])
    validation_condition_tensor = _tensor64(scales["normalized_validation_conditions"])
    target_scale = scales["target_scale"]
    target = _tensor64(
        (train_fields - train_initial[:, :, None, :]) / target_scale.reshape(1, 2, 1, 1)
    )
    times = torch.linspace(0.0, 1.0, TIME_POINTS, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, SPACE_POINTS, dtype=torch.float64)

    torch.manual_seed(seed)
    model = SpaceTimeFNO2d(CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history: list[dict[str, float]] = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.train()
        for update in range(UPDATES):
            optimizer.zero_grad(set_to_none=True)
            normalized_prediction = model(
                train_initial_tensor,
                train_condition_tensor,
                times=times,
                positions=positions,
            )
            normalized_correction = normalized_prediction - train_initial_tensor[:, :, None, :]
            loss = torch.mean((normalized_correction - target) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite FNO2D loss in fold {fold['fold']}, seed {seed}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRADIENT_CLIP, error_if_nonfinite=True
            )
            optimizer.step()
            history.append(
                {
                    "update": update + 1,
                    "loss": float(loss.detach()),
                    "gradient_norm_before_clip": float(gradient_norm),
                }
            )
    training_seconds = time.perf_counter() - started

    model.eval()
    with torch.no_grad():
        normalized_prediction = model(
            validation_initial_tensor,
            validation_condition_tensor,
            times=times,
            positions=positions,
        )
    prediction = _physical_prediction(
        normalized_prediction,
        validation_initial_tensor,
        validation_initial,
        target_scale,
    )
    truth = data["fields"][validation_rows]
    groups = data["parameter_groups"][validation_rows]
    case_hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
    stages = data["stages"][validation_rows]

    branch_dir = output / "neural" / MODEL_NAME / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
    branch_dir.mkdir(parents=True, exist_ok=False)
    model_path = branch_dir / "model.pt"
    torch.save(
        {
            "schema": "fno2d_training_role_case_cv_v1",
            "model": MODEL_NAME,
            "config": asdict(CONFIG),
            "state_dict": model.state_dict(),
            "condition_mean": _tensor64(scales["condition_mean"]),
            "condition_scale": _tensor64(scales["condition_scale"]),
            "entry_mean": _tensor64(scales["entry_mean"]),
            "entry_scale": _tensor64(scales["entry_scale"]),
            "target_scale": _tensor64(target_scale),
            "seed": seed,
            "fold": fold["fold"],
            "updates": UPDATES,
            "training_case_hashes": fold["training_case_hashes"],
        },
        model_path,
    )
    torch.save(
        {
            "schema": "fno2d_training_role_case_cv_training_state_v1",
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "updates_completed": UPDATES,
            "last_training_loss": history[-1]["loss"],
        },
        branch_dir / "training_state.pt",
    )
    _write_json(branch_dir / "training_history.json", history)

    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    restored = SpaceTimeFNO2d(CONFIG)
    restored.load_state_dict(payload["state_dict"])
    restored.eval()
    with torch.no_grad():
        replay_normalized = restored(
            validation_initial_tensor,
            validation_condition_tensor,
            times=times,
            positions=positions,
        )
    replay = _physical_prediction(replay_normalized, validation_initial_tensor, validation_initial, target_scale)
    replay_difference = float(np.max(np.abs(replay - prediction)))
    if replay_difference > REPLAY_TOLERANCE:
        raise RuntimeError(f"checkpoint replay failed in fold {fold['fold']}, seed {seed}")
    if float(np.max(np.abs(prediction[:, :, 0, :] - validation_initial))) != 0.0:
        raise RuntimeError(f"hard entry-field contract failed in fold {fold['fold']}, seed {seed}")

    np.savez_compressed(
        branch_dir / "validation_predictions.npz",
        prediction=prediction,
        truth=truth,
        parameter_group=groups,
        case_sha256=case_hashes,
        stage=stages,
    )
    metrics = {
        "status": "completed_training_role_fno2d_fit",
        "model": MODEL_NAME,
        "fold": fold["fold"],
        "seed": seed,
        "updates": UPDATES,
        "training_seconds": training_seconds,
        "parameter_count": int(model.parameter_report()["trainable"]),
        "training_case_hashes": fold["training_case_hashes"],
        "validation_cases": fold["validation_cases"],
        "validation": _score_full(prediction, truth, groups, case_hashes, stages),
        "training_loss_first": history[0]["loss"],
        "training_loss_last": history[-1]["loss"],
        "checkpoint_replay_max_abs_difference": replay_difference,
        "checkpoint_sha256": _sha256_file(model_path),
        "protocol_sha256": protocol_sha256,
        "fresh_solver_calls": 0,
    }
    _write_json(branch_dir / "metrics.json", metrics)
    return metrics


def _mean_sd(values: list[float]) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": [float(value) for value in values],
    }


def _metric_aggregate(seed_scores: dict[str, dict[str, Any]], metric_names: tuple[str, ...]) -> dict[str, Any]:
    return {
        metric: _mean_sd([float(seed_scores[str(seed)][metric]) for seed in SEEDS])
        for metric in metric_names
    }


def _build_summary(output: Path, data: dict[str, Any], folds: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    seed_scores: dict[str, dict[str, Any]] = {}
    seed_group_scores: dict[str, Any] = {}
    seed_stage_scores: dict[str, Any] = {}
    fit_seconds = []
    for fold in folds:
        for seed in SEEDS:
            metrics = json.loads(
                (output / "neural" / MODEL_NAME / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8")
            )
            fit_seconds.append(float(metrics["training_seconds"]))
    for seed in SEEDS:
        predictions = []
        truths = []
        groups = []
        case_hashes = []
        stages = []
        for fold in folds:
            path = output / "neural" / MODEL_NAME / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "validation_predictions.npz"
            with np.load(path, allow_pickle=False) as saved:
                predictions.append(saved["prediction"])
                truths.append(saved["truth"])
                groups.append(saved["parameter_group"])
                case_hashes.append(saved["case_sha256"].astype(str))
                stages.append(saved["stage"])
        pooled = _score_full(
            np.concatenate(predictions, axis=0),
            np.concatenate(truths, axis=0),
            np.concatenate(groups, axis=0),
            np.concatenate(case_hashes, axis=0),
            np.concatenate(stages, axis=0),
        )
        seed_scores[str(seed)] = {
            key: pooled[key]
            for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
        }
        seed_group_scores[str(seed)] = pooled["by_parameter"]
        seed_stage_scores[str(seed)] = pooled["by_stage"]

    scalar_metrics = ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
    group_aggregate = {
        group: {
            metric: _mean_sd([float(seed_group_scores[str(seed)][group][metric]) for seed in SEEDS])
            for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
        }
        for group in ("1", "2")
    }
    stage_aggregate = {
        stage: {
            metric: _mean_sd([float(seed_stage_scores[str(seed)][stage][metric]) for seed in SEEDS])
            for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
        }
        for stage in ("2", "4")
    }
    comparison = json.loads((REFERENCE_OUTPUT / "summary.json").read_text(encoding="utf-8"))
    neural_comparison = {
        name: {
            "trainable_parameters": model["trainable_parameters"],
            "pooled_oof_mean_sd_across_seeds": model["pooled_oof_score"],
            "parameter_group_mean_sd_across_seeds": model["parameter_group_oof_score"],
        }
        for name, model in comparison["models"].items()
        if name != "POD_Ridge"
    }
    neural_comparison["POD_Ridge"] = {
        "trainable_parameters": None,
        "pooled_oof_mean_sd_across_seeds": comparison["models"]["POD_Ridge"]["pooled_oof_score"],
        "parameter_group_mean_sd_across_seeds": comparison["models"]["POD_Ridge"]["parameter_group_oof_score"],
    }
    output_files = sorted(
        path for path in output.rglob("*") if path.is_file() and path.name not in {"summary.json", "verification.json"}
    )
    artifact_sha256 = {path.relative_to(output).as_posix(): _sha256_file(path) for path in output_files}
    return {
        "status": "completed_training_role_fno2d_case_cv",
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "training_case_count": data["training_case_count"],
        "training_field_count": data["training_field_count"],
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "fold_count": len(folds),
        "seed_count": len(SEEDS),
        "fit_count": len(folds) * len(SEEDS),
        "updates_per_fit": UPDATES,
        "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
        "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
        "training_seconds_by_fit": fit_seconds,
        "total_fit_seconds": float(sum(fit_seconds)),
        "total_wall_seconds": float(wall_seconds),
        "fno2d_oof": {
            "pooled_oof_mean_sd_across_seeds": _metric_aggregate(seed_scores, scalar_metrics),
            "parameter_group_mean_sd_across_seeds": group_aggregate,
            "stage_mean_sd_across_seeds": stage_aggregate,
            "seed_pooled_oof_scores": seed_scores,
        },
        "matched_reference_models": neural_comparison,
        "promotion_decision": "No promotion; this is training-role cross-validation only.",
        "artifact_sha256": artifact_sha256,
    }


def _verify_existing(output: Path, *, persist: bool) -> dict[str, Any]:
    output = Path(output).resolve()
    protocol_path = output / "protocol.json"
    summary_path = output / "summary.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = _load_training_only()
    folds = _folds(data)
    reference = _reference_evidence(data, folds)
    protocol_sha256 = _sha256_file(protocol_path)
    if protocol.get("status") != "prepared_training_role_fno2d_case_cv":
        raise ValueError("unexpected FNO2D protocol status")
    if protocol.get("data_contract", {}).get("dataset_file_sha256") != data["dataset_file_sha256"]:
        raise ValueError("dataset file hashes changed after training")
    if protocol.get("fold_assignment") != _fold_view(folds):
        raise ValueError("FNO2D folds differ from the current six-fold operator comparison")
    if protocol.get("reference_study", {}).get("protocol_sha256") != reference["protocol_sha256"]:
        raise ValueError("the matched operator reference changed after protocol freeze")
    expected_sources = {
        "runner": _sha256_file(Path(__file__).resolve()),
        "fno2d_model": _sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
        "cohort_operator_runner": _sha256_file(ROOT / "examples/operator_training_cohort_case_cv.py"),
        "cohort_operator_protocol": reference["protocol_sha256"],
        "cohort_operator_verification": reference["verification_sha256"],
    }
    if protocol.get("source_sha256") != expected_sources:
        raise ValueError("one or more source hashes changed after protocol freeze")

    times = torch.linspace(0.0, 1.0, TIME_POINTS, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, SPACE_POINTS, dtype=torch.float64)
    checkpoint_count = 0
    max_replay_difference = 0.0
    with threadpool_limits(limits=1):
        for fold in folds:
            train_rows = fold["training_rows"]
            validation_rows = fold["validation_rows"]
            scales = _scalers(
                data["initial"][train_rows],
                data["initial"][validation_rows],
                data["conditions"][train_rows],
                data["conditions"][validation_rows],
                data["fields"][train_rows],
            )
            for seed in SEEDS:
                branch_dir = output / "neural" / MODEL_NAME / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                metrics = json.loads((branch_dir / "metrics.json").read_text(encoding="utf-8"))
                model_path = branch_dir / "model.pt"
                if metrics.get("checkpoint_sha256") != _sha256_file(model_path):
                    raise ValueError(f"checkpoint hash mismatch for fold {fold['fold']}, seed {seed}")
                if metrics.get("protocol_sha256") != protocol_sha256:
                    raise ValueError(f"protocol hash mismatch for fold {fold['fold']}, seed {seed}")
                payload = torch.load(model_path, map_location="cpu", weights_only=True)
                if payload.get("config") != asdict(CONFIG) or payload.get("seed") != seed or payload.get("fold") != fold["fold"]:
                    raise ValueError(f"checkpoint metadata mismatch for fold {fold['fold']}, seed {seed}")
                if payload.get("updates") != UPDATES or metrics.get("updates") != UPDATES:
                    raise ValueError(f"update count mismatch for fold {fold['fold']}, seed {seed}")
                if payload.get("training_case_hashes") != fold["training_case_hashes"]:
                    raise ValueError(f"training manifest mismatch for fold {fold['fold']}, seed {seed}")
                if metrics.get("training_case_hashes") != fold["training_case_hashes"]:
                    raise ValueError(f"metric training manifest mismatch for fold {fold['fold']}, seed {seed}")
                for key in ("condition_mean", "condition_scale", "entry_mean", "entry_scale", "target_scale"):
                    actual = payload[key].detach().cpu().numpy()
                    if not np.array_equal(actual, scales[key]):
                        raise ValueError(f"fold-local scaler mismatch for {key}, fold {fold['fold']}")
                history = json.loads((branch_dir / "training_history.json").read_text(encoding="utf-8"))
                if len(history) != UPDATES or [int(row["update"]) for row in history] != list(range(1, UPDATES + 1)):
                    raise ValueError(f"training history update sequence mismatch for fold {fold['fold']}, seed {seed}")
                if not all(math.isfinite(float(row["loss"])) and math.isfinite(float(row["gradient_norm_before_clip"])) for row in history):
                    raise ValueError(f"non-finite training record in fold {fold['fold']}, seed {seed}")
                training_state = torch.load(branch_dir / "training_state.pt", map_location="cpu", weights_only=True)
                if training_state.get("updates_completed") != UPDATES or "optimizer_state_dict" not in training_state or "torch_rng_state" not in training_state:
                    raise ValueError(f"optimizer/RNG state incomplete in fold {fold['fold']}, seed {seed}")

                validation_initial = data["initial"][validation_rows]
                normalized_initial = _tensor64(scales["normalized_validation_initial"])
                normalized_conditions = _tensor64(scales["normalized_validation_conditions"])
                model = SpaceTimeFNO2d(CONFIG)
                model.load_state_dict(payload["state_dict"])
                model.eval()
                with torch.no_grad():
                    normalized_prediction = model(
                        normalized_initial,
                        normalized_conditions,
                        times=times,
                        positions=positions,
                    )
                prediction = _physical_prediction(
                    normalized_prediction,
                    normalized_initial,
                    validation_initial,
                    scales["target_scale"],
                )
                with np.load(branch_dir / "validation_predictions.npz", allow_pickle=False) as saved:
                    saved_prediction = saved["prediction"]
                    if not np.array_equal(saved["truth"], data["fields"][validation_rows]):
                        raise ValueError(f"validation field mismatch for fold {fold['fold']}, seed {seed}")
                    if not np.array_equal(saved["parameter_group"], data["parameter_groups"][validation_rows]):
                        raise ValueError(f"parameter group mismatch for fold {fold['fold']}, seed {seed}")
                    if not np.array_equal(saved["case_sha256"].astype(str), np.asarray(data["case_hashes"], dtype="U64")[validation_rows]):
                        raise ValueError(f"case hash mismatch for fold {fold['fold']}, seed {seed}")
                    if not np.array_equal(saved["stage"], data["stages"][validation_rows]):
                        raise ValueError(f"stage mismatch for fold {fold['fold']}, seed {seed}")
                difference = float(np.max(np.abs(prediction - saved_prediction)))
                max_replay_difference = max(max_replay_difference, difference)
                if difference > REPLAY_TOLERANCE:
                    raise ValueError(f"checkpoint replay mismatch for fold {fold['fold']}, seed {seed}")
                if float(np.max(np.abs(prediction[:, :, 0, :] - validation_initial))) != 0.0:
                    raise ValueError(f"exact entry gate failed for fold {fold['fold']}, seed {seed}")
                score = _score_full(
                    prediction,
                    data["fields"][validation_rows],
                    data["parameter_groups"][validation_rows],
                    np.asarray(data["case_hashes"], dtype="U64")[validation_rows],
                    data["stages"][validation_rows],
                )
                if score != metrics.get("validation"):
                    raise ValueError(f"validation score replay mismatch for fold {fold['fold']}, seed {seed}")
                checkpoint_count += 1

    if checkpoint_count != len(folds) * len(SEEDS):
        raise ValueError("not all FNO2D checkpoints were verified")
    expected_summary = _build_summary(output, data, folds, float(summary["total_wall_seconds"]))
    actual_summary = {key: value for key, value in summary.items() if key != "preflight"}
    if expected_summary != actual_summary:
        raise ValueError("OOF metrics, timing or artifact inventory do not replay")
    verification = {
        "status": "verified_training_role_fno2d_case_cv",
        "protocol_sha256": protocol_sha256,
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "verified_checkpoints": checkpoint_count,
        "maximum_replay_difference": max_replay_difference,
        "replay_tolerance": REPLAY_TOLERANCE,
        "exact_entry_gate_max_error_K": 0.0,
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
        "pooled_oof_metrics_recomputed": True,
        "artifact_hashes_match": True,
    }
    if persist:
        _write_json(output / "verification.json", verification)
    return verification


def run(output: Path) -> dict[str, Any]:
    output = Path(output).resolve()
    preflight = _preflight(output)
    data = _load_training_only()
    folds = _folds(data)
    protocol = _protocol(data, folds, output)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "protocol.json", protocol)
    protocol_sha256 = _sha256_file(output / "protocol.json")
    started = time.perf_counter()
    torch.set_num_threads(1)
    for fold in folds:
        for seed in SEEDS:
            _fit_one(
                seed=seed,
                fold=fold,
                data=data,
                output=output,
                protocol_sha256=protocol_sha256,
            )
    wall_seconds = time.perf_counter() - started
    summary = _build_summary(output, data, folds, wall_seconds)
    summary["preflight"] = preflight
    _write_json(output / "summary.json", summary)
    verification = _verify_existing(output, persist=True)
    return {"summary": summary, "verification": verification}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.preflight and args.verify_only:
        parser.error("--preflight and --verify-only cannot be used together")
    if args.preflight:
        result = _preflight(args.output)
    elif args.verify_only:
        result = _verify_existing(args.output, persist=False)
    else:
        result = run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

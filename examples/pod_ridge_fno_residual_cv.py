"""Screen a POD/Ridge baseline with cross-fitted FNO2D residual correction.

The outer folds match the existing WP4 case-grouped comparison. Within every
outer training fold, leave-one-case-out POD predictions create residual labels
for the FNO, avoiding in-sample POD residual targets. Official test labels and
physical solvers are never accessed.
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from SciML.models.operators.fno2d import FNO2DConfig, SpaceTimeFNO2d
from examples.fno2d_case_cv import (
    GRADIENT_CLIP,
    LEARNING_RATE,
    REPLAY_TOLERANCE,
    SEEDS,
    UPDATES,
    WEIGHT_DECAY,
    _folds,
    _load_training_only,
    _score,
    _sha256_bytes,
    _sha256_file,
    _write_json,
)
from examples.operator_case_grouped_parity import (
    BranchTrunkOperator,
    DenseFieldMLP,
    FOURIER_BANDS,
    HIDDEN,
    LATENT,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/pod_ridge_fno_residual_cv_20261201_r1"
FNO_REFERENCE = ROOT / "evidence/local_studies/fno2d_case_cv_20261201_r1"
PARITY_REFERENCE = ROOT / "evidence/local_studies/operator_case_grouped_parity_20261201_r2"
NORMALIZED_FNO_REFERENCE = ROOT / "evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1"
CAPACITY_RUNNER = ROOT / "examples/fno2d_case_cv.py"
PARITY_RUNNER = ROOT / "examples/operator_case_grouped_parity.py"
TIME_POINTS = 50
SPACE_POINTS = 101
POD_RANK = 16
POD_ALPHA = 1.0
CONFIG = FNO2DConfig(width=16, modes_time=6, modes_space=10, layers=3, condition_dim=11, output_channels=2)
ARCHITECTURE_CONTROLS = ("dense_mlp", "deeponet", "fourier_feature_operator")


def _tensor64(value: np.ndarray | torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float64)


def _reference_hashes() -> dict[str, str]:
    return {
        "fno_capacity_protocol": _sha256_file(FNO_REFERENCE / "protocol.json"),
        "fno_capacity_summary": _sha256_file(FNO_REFERENCE / "summary.json"),
        "fno_capacity_verification": _sha256_file(FNO_REFERENCE / "verification.json"),
        "operator_parity_protocol": _sha256_file(PARITY_REFERENCE / "protocol.json"),
        "operator_parity_summary": _sha256_file(PARITY_REFERENCE / "summary.json"),
        "operator_parity_verification": _sha256_file(PARITY_REFERENCE / "verification.json"),
        "normalized_fno_protocol": _sha256_file(NORMALIZED_FNO_REFERENCE / "protocol.json"),
        "normalized_fno_summary": _sha256_file(NORMALIZED_FNO_REFERENCE / "summary.json"),
        "normalized_fno_verification": _sha256_file(NORMALIZED_FNO_REFERENCE / "verification.json"),
    }


def _validate_references(data: dict[str, Any]) -> dict[str, str]:
    references = {
        "fno_capacity": FNO_REFERENCE,
        "operator_parity": PARITY_REFERENCE,
        "normalized_fno": NORMALIZED_FNO_REFERENCE,
    }
    expected_statuses = {
        "fno_capacity": "verified_fno2d_case_group_capacity_cv",
        "operator_parity": "verified_case_grouped_operator_parity",
        "normalized_fno": "verified_normalized_fno2d_operator_parity",
    }
    for name, root in references.items():
        protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
        verification = json.loads((root / "verification.json").read_text(encoding="utf-8"))
        contract = protocol.get("data_contract", {})
        if verification.get("status") != expected_statuses[name]:
            raise ValueError(f"reference {name} is not in its verified state")
        if contract.get("training_fields_sha256") != data["training_fields_sha256"]:
            raise ValueError(f"reference {name} uses a different training-field archive")
        if contract.get("training_condition_metadata_sha256") != data["training_metadata_sha256"]:
            raise ValueError(f"reference {name} uses different case metadata")
        if verification.get("official_test_labels_loaded") is not False or verification.get("fresh_solver_calls") != 0:
            raise ValueError(f"reference {name} violates the data or solver access contract")
    return _reference_hashes()


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)))))


def _hash_case(case_id: str) -> str:
    return _sha256_bytes(case_id.encode("utf-8"))


def _case_rows(data: dict[str, Any], rows: np.ndarray) -> dict[str, np.ndarray]:
    return {
        case_id: np.asarray([row for row in rows if data["case_ids"][row] == case_id], dtype=np.int64)
        for case_id in dict.fromkeys(data["case_ids"][row] for row in rows)
    }


def _design_matrix(initial: np.ndarray, conditions: np.ndarray) -> np.ndarray:
    return np.concatenate((initial.reshape(len(initial), -1), conditions), axis=1)


def _fit_pod_model(fields: np.ndarray, initial: np.ndarray, conditions: np.ndarray) -> dict[str, Any]:
    """Fit a fold-local residual POD basis and Ridge coefficient map."""
    residual = (fields - initial[:, :, None, :]).reshape(len(fields), -1)
    mean = residual.mean(axis=0)
    centered = residual - mean
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    rank = min(POD_RANK, len(fields) - 1, right_vectors.shape[0])
    basis = right_vectors[:rank]
    coefficients = centered @ basis.T
    inputs = _design_matrix(initial, conditions)
    input_scaler = StandardScaler().fit(inputs)
    coefficient_scaler = StandardScaler().fit(coefficients)
    regressor = Ridge(alpha=POD_ALPHA).fit(
        input_scaler.transform(inputs), coefficient_scaler.transform(coefficients)
    )
    return {
        "mean": mean,
        "basis": basis,
        "input_scaler": input_scaler,
        "coefficient_scaler": coefficient_scaler,
        "regressor": regressor,
        "rank": rank,
    }


def _predict_pod(model: dict[str, Any], initial: np.ndarray, conditions: np.ndarray) -> np.ndarray:
    inputs = _design_matrix(initial, conditions)
    normalized = model["regressor"].predict(model["input_scaler"].transform(inputs))
    coefficients = model["coefficient_scaler"].inverse_transform(normalized)
    residual = model["mean"] + coefficients @ model["basis"]
    residual = residual.reshape(len(initial), 2, TIME_POINTS, SPACE_POINTS)
    gate = -np.expm1(-4.0 * np.linspace(0.0, 1.0, TIME_POINTS, dtype=np.float64))
    return initial[:, :, None, :] + gate[None, None, :, None] * residual


def _fit_cross_fitted_pod_targets(data: dict[str, Any], train_rows: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate out-of-case POD predictions for every outer training case."""
    targets = np.empty_like(data["fields"][train_rows], dtype=np.float64)
    rows_by_case = _case_rows(data, train_rows)
    audit_cases = []
    for held_case, held_rows in rows_by_case.items():
        inner_train_rows = train_rows[~np.isin(train_rows, held_rows)]
        if not len(inner_train_rows) or set(data["case_ids"][row] for row in inner_train_rows) & {held_case}:
            raise ValueError("inner POD split is not case-disjoint")
        model = _fit_pod_model(
            data["fields"][inner_train_rows],
            data["initial"][inner_train_rows],
            data["conditions"][inner_train_rows],
        )
        prediction = _predict_pod(model, data["initial"][held_rows], data["conditions"][held_rows])
        if prediction.shape != data["fields"][held_rows].shape or not np.isfinite(prediction).all():
            raise ValueError("inner held-case POD produced invalid residual targets")
        targets[np.isin(train_rows, held_rows)] = data["fields"][held_rows] - prediction
        audit_cases.append(
            {
                "held_case_sha256": _hash_case(held_case),
                "pod_training_case_hashes": sorted({_hash_case(str(data["case_ids"][row])) for row in inner_train_rows}),
                "held_rows": int(len(held_rows)),
                "pod_rank": model["rank"],
            }
        )
    if not np.isfinite(targets).all():
        raise ValueError("cross-fitted residual target array has unfilled or non-finite values")
    return targets, {"case_count": len(rows_by_case), "leave_one_complete_case_out": True, "folds": audit_cases}


def _input_scalers(data: dict[str, Any], train_rows: np.ndarray, validation_rows: np.ndarray) -> dict[str, np.ndarray]:
    train_conditions = data["conditions"][train_rows]
    validation_conditions = data["conditions"][validation_rows]
    condition_mean = train_conditions.mean(axis=0)
    condition_scale = train_conditions.std(axis=0)
    condition_scale = np.where(condition_scale > 0.0, condition_scale, 1.0)
    train_initial = data["initial"][train_rows]
    validation_initial = data["initial"][validation_rows]
    entry_mean = train_initial.mean(axis=(0, 2), keepdims=True)
    entry_scale = train_initial.std(axis=(0, 2), keepdims=True)
    entry_scale = np.where(entry_scale > 1e-8, entry_scale, 1.0)
    return {
        "condition_mean": condition_mean,
        "condition_scale": condition_scale,
        "entry_mean": entry_mean,
        "entry_scale": entry_scale,
        "train_conditions": (train_conditions - condition_mean) / condition_scale,
        "validation_conditions": (validation_conditions - condition_mean) / condition_scale,
        "train_initial": (train_initial - entry_mean) / entry_scale,
        "validation_initial": (validation_initial - entry_mean) / entry_scale,
    }


def _coordinates(*, fourier: bool) -> torch.Tensor:
    times = np.linspace(0.0, 1.0, TIME_POINTS, dtype=np.float64)
    positions = np.linspace(0.0, 1.0, SPACE_POINTS, dtype=np.float64)
    time_grid, position_grid = np.meshgrid(times, positions, indexing="ij")
    channels = []
    for channel in range(2):
        base = [time_grid.reshape(-1), position_grid.reshape(-1), np.full(TIME_POINTS * SPACE_POINTS, channel)]
        if fourier:
            for coordinate in (time_grid.reshape(-1), position_grid.reshape(-1)):
                for band in FOURIER_BANDS:
                    base.extend((np.sin(2.0 * np.pi * band * coordinate), np.cos(2.0 * np.pi * band * coordinate)))
        channels.append(np.column_stack(base))
    return _tensor64(np.stack(channels, axis=0))


def _correction_model(name: str, input_dim: int) -> torch.nn.Module:
    if name == "FNO2D":
        return SpaceTimeFNO2d(CONFIG)
    if name == "dense_mlp":
        return DenseFieldMLP(input_dim, HIDDEN)
    if name == "deeponet":
        return BranchTrunkOperator(input_dim, fourier_trunk=False, hidden=HIDDEN, latent=LATENT)
    if name == "fourier_feature_operator":
        return BranchTrunkOperator(input_dim, fourier_trunk=True, hidden=HIDDEN, latent=LATENT)
    raise KeyError(name)


def _parameter_count(model: torch.nn.Module) -> int:
    return sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)


def _protocol(data: dict[str, Any], folds: list[dict[str, Any]], references: dict[str, str], output: Path) -> dict[str, Any]:
    correction_input_dim = 11 + 2 * SPACE_POINTS
    return {
        "status": "prepared_pod_ridge_fno_residual_case_grouped_cv",
        "purpose": "Test whether a neural correction to a low-rank POD/Ridge field predictor reduces held-case error.",
        "data_contract": {
            "training_fields_sha256": data["training_fields_sha256"],
            "training_condition_metadata_sha256": data["training_metadata_sha256"],
            "training_case_count": len(data["case_groups"]),
            "training_field_count": len(data["fields"]),
            "official_test_labels_loaded": False,
            "official_test_labels_used_for_selection": False,
            "physical_solver_calls": 0,
        },
        "reference_hashes": references,
        "fold_assignment": [
            {"fold": fold["fold"], "training_case_hashes": fold["training_case_hashes"], "validation_cases": fold["validation_cases"]}
            for fold in folds
        ],
        "models": {
            "base": {"family": "POD/Ridge residual subspace regression", "rank": POD_RANK, "ridge_alpha": POD_ALPHA},
            "correction_candidates": {
                "FNO2D": {"family": "regular-grid space-time Fourier neural operator", "config": asdict(CONFIG), "trainable_parameters": _parameter_count(_correction_model("FNO2D", correction_input_dim))},
                "dense_mlp": {"family": "dense fixed-grid residual corrector", "hidden": HIDDEN, "trainable_parameters": _parameter_count(_correction_model("dense_mlp", correction_input_dim))},
                "deeponet": {"family": "branch-trunk residual corrector", "hidden": HIDDEN, "latent": LATENT, "trainable_parameters": _parameter_count(_correction_model("deeponet", correction_input_dim))},
                "fourier_feature_operator": {"family": "branch-trunk residual corrector with Fourier coordinates", "hidden": HIDDEN, "latent": LATENT, "bands": list(FOURIER_BANDS), "trainable_parameters": _parameter_count(_correction_model("fourier_feature_operator", correction_input_dim))},
            },
        },
        "training": {
            "seeds": list(SEEDS), "updates_per_fit": UPDATES, "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "gradient_clip_norm": GRADIENT_CLIP, "dtype": "CPU float64", "batching": "full batch",
            "fit_count": len(folds) * len(SEEDS) * 4,
            "estimated_cpu_minutes": {"low": 50, "high": 70},
            "estimate_basis": "Measured reference: 12 normalized FNO2D fits took 33.7 minutes and 36 MLP/DeepONet/Fourier fits took 18.4 minutes; the 48 residual fits plus deterministic replay are budgeted at 50–70 minutes.",
        },
        "residual_target_contract": {
            "base_prediction_for_neural_training": "outer-training case prediction from a POD/Ridge model fit to the other five complete outer-training cases; repeated leave-one-case-out over all six cases",
            "outer_validation_base_prediction": "POD/Ridge fitted on all six outer-training cases only",
            "target": "truth minus the corresponding out-of-case POD/Ridge prediction",
            "reason": "Cross-fitting prevents the neural correction from learning only the optimistic in-sample POD residual.",
            "entry_field": "POD baseline and gated neural correction both equal the observed entry field exactly at local time zero",
            "final_corrected_prediction": "fold-local POD/Ridge prediction plus gated neural residual correction",
        },
        "evaluation": {
            "design": "Same four complete-case outer folds as WP4 operator comparison; each validation fold contains one Parameter 1 and one Parameter 2 case.",
            "primary_metric": "pooled out-of-fold full-field RMSE",
            "required_strata": ["Parameter 1", "Parameter 2", "SMA", "HTF", "held-out case"],
            "promotion_permitted": False,
            "independent_generalization_claim_permitted": False,
        },
        "source_sha256": {
            "runner": _sha256_file(Path(__file__).resolve()),
            "fno2d_model": _sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
            "capacity_runner": _sha256_file(CAPACITY_RUNNER),
            "parity_runner": _sha256_file(PARITY_RUNNER),
            "training_fields_archive": data["training_fields_sha256"],
        },
        "output_path": output.relative_to(ROOT).as_posix(),
    }


def _fit_one(
    *, name: str, seed: int, fold: dict[str, Any], data: dict[str, Any], output: Path,
    protocol_sha256: str, crossfit_targets: np.ndarray, crossfit_audit: dict[str, Any],
    pod_model: dict[str, Any], pod_validation: np.ndarray,
) -> dict[str, Any]:
    train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
    scales = _input_scalers(data, train_rows, validation_rows)
    train_conditions, validation_conditions = scales["train_conditions"], scales["validation_conditions"]
    train_initial, validation_initial = scales["train_initial"], scales["validation_initial"]
    residual_targets = crossfit_targets
    residual_scale = np.sqrt(np.mean(np.square(residual_targets), axis=(0, 2, 3))).clip(min=0.1)
    normalized_target = residual_targets / residual_scale.reshape(1, 2, 1, 1)
    train_flat = np.concatenate((train_conditions, train_initial.reshape(len(train_rows), -1)), axis=1)
    validation_flat = np.concatenate((validation_conditions, validation_initial.reshape(len(validation_rows), -1)), axis=1)
    times = torch.linspace(0.0, 1.0, TIME_POINTS, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, SPACE_POINTS, dtype=torch.float64)
    gate = -torch.expm1(-4.0 * times).reshape(1, 1, TIME_POINTS, 1)
    train_initial_t, validation_initial_t = _tensor64(train_initial), _tensor64(validation_initial)
    train_conditions_t, validation_conditions_t = _tensor64(train_conditions), _tensor64(validation_conditions)
    train_flat_t, validation_flat_t = _tensor64(train_flat), _tensor64(validation_flat)
    target_t = _tensor64(normalized_target)
    trunk = _coordinates(fourier=name == "fourier_feature_operator") if name != "dense_mlp" and name != "FNO2D" else None
    torch.manual_seed(seed)
    model = _correction_model(name, train_flat.shape[1])
    parameter_count = _parameter_count(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.train()
        for update in range(UPDATES):
            optimizer.zero_grad(set_to_none=True)
            if name == "FNO2D":
                normalized_correction = model(train_initial_t, train_conditions_t, times=times, positions=positions) - train_initial_t[:, :, None, :]
                corrected_residual = normalized_correction
            else:
                normalized_correction = model(train_flat_t, trunk)
                corrected_residual = gate * normalized_correction
            loss = torch.mean((corrected_residual - target_t) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite residual-correction loss in {name}, fold {fold['fold']}, seed {seed}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP, error_if_nonfinite=True)
            optimizer.step()
            history.append({"update": update + 1, "loss": float(loss.detach()), "gradient_norm_before_clip": float(grad_norm)})
    training_seconds = time.perf_counter() - started

    if name == "FNO2D":
        model.eval()
        with torch.no_grad():
            raw_correction = (model(validation_initial_t, validation_conditions_t, times=times, positions=positions) - validation_initial_t[:, :, None, :]).cpu().numpy()
    else:
        model.eval()
        with torch.no_grad():
            raw_correction = model(validation_flat_t, trunk).cpu().numpy()
        raw_correction *= (-np.expm1(-4.0 * np.linspace(0.0, 1.0, TIME_POINTS))).reshape(1, 1, TIME_POINTS, 1)
    prediction = pod_validation + raw_correction * residual_scale.reshape(1, 2, 1, 1)
    truth = data["fields"][validation_rows]
    groups = data["parameter_groups"][validation_rows]
    case_hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]

    branch = output / "corrections" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
    branch.mkdir(parents=True, exist_ok=False)
    checkpoint = branch / "model.pt"
    payload: dict[str, Any] = {
        "schema": "pod_ridge_fno_residual_cv_v1", "model": name,
        "model_config": asdict(CONFIG) if name == "FNO2D" else {"hidden": HIDDEN, "latent": LATENT, "fourier_bands": list(FOURIER_BANDS)},
        "state_dict": model.state_dict(), "condition_mean": _tensor64(scales["condition_mean"]),
        "condition_scale": _tensor64(scales["condition_scale"]), "entry_mean": _tensor64(scales["entry_mean"]),
        "entry_scale": _tensor64(scales["entry_scale"]), "residual_scale": _tensor64(residual_scale),
        "seed": seed, "fold": fold["fold"], "updates": UPDATES,
        "training_case_hashes": fold["training_case_hashes"],
    }
    if name == "FNO2D":
        torch.save(payload | {"config": asdict(CONFIG)}, checkpoint)
    else:
        torch.save(payload | {"input_dim": int(train_flat.shape[1]), "fourier_trunk": name == "fourier_feature_operator"}, checkpoint)
    torch.save({
        "schema": "pod_ridge_fno_residual_training_state_v1", "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(), "updates_completed": UPDATES,
        "last_training_loss": history[-1]["loss"],
    }, branch / "training_state.pt")
    history_path = branch / "training_history.json"
    _write_json(history_path, history)

    prediction_path = branch / "validation_predictions.npz"
    np.savez_compressed(
        prediction_path, prediction=prediction, pod_prediction=pod_validation, truth=truth,
        parameter_group=groups, case_sha256=case_hashes, stage=data["stages"][validation_rows],
        cycle=data["cycles"][validation_rows],
    )
    metrics = {
        "status": "completed_pod_ridge_neural_residual_correction", "model": name,
        "fold": fold["fold"], "seed": seed, "updates": UPDATES, "training_seconds": training_seconds,
        "trainable_parameters": parameter_count, "training_case_hashes": fold["training_case_hashes"],
        "validation_cases": fold["validation_cases"], "cross_fitted_pod_training": crossfit_audit,
        "pod_rank": int(pod_model["rank"]), "residual_scale_K": residual_scale.tolist(),
        "validation": _score(prediction, truth, groups, case_hashes),
        "validation_pod_baseline": _score(pod_validation, truth, groups, case_hashes),
        "training_loss_first": history[0]["loss"], "training_loss_last": history[-1]["loss"],
        "checkpoint_sha256": _sha256_file(checkpoint), "validation_predictions_sha256": _sha256_file(prediction_path),
        "training_state_sha256": _sha256_file(branch / "training_state.pt"), "training_history_sha256": _sha256_file(history_path),
        "protocol_sha256": protocol_sha256, "fresh_solver_calls": 0,
    }
    _write_json(branch / "metrics.json", metrics)
    return metrics


def _fit_pod_baseline(fold: dict[str, Any], data: dict[str, Any], output: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
    model = _fit_pod_model(data["fields"][train_rows], data["initial"][train_rows], data["conditions"][train_rows])
    prediction = _predict_pod(model, data["initial"][validation_rows], data["conditions"][validation_rows])
    truth = data["fields"][validation_rows]
    groups = data["parameter_groups"][validation_rows]
    hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
    directory = output / "baselines" / f"fold_{fold['fold']:02d}"
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "POD_Ridge_validation_predictions.npz", prediction=prediction, truth=truth, parameter_group=groups, case_sha256=hashes, stage=data["stages"][validation_rows], cycle=data["cycles"][validation_rows])
    _write_json(directory / "POD_Ridge_metrics.json", {
        "status": "completed_pod_ridge_outer_fold_baseline", "model": "POD_Ridge", "fold": fold["fold"],
        "training_case_hashes": fold["training_case_hashes"], "validation_cases": fold["validation_cases"],
        "validation": _score(prediction, truth, groups, hashes), "fresh_solver_calls": 0,
    })
    return model, prediction


def _pooled(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    return _score(
        np.concatenate([row["prediction"] for row in rows]), np.concatenate([row["truth"] for row in rows]),
        np.concatenate([row["parameter_group"] for row in rows]), np.concatenate([row["case_sha256"].astype(str) for row in rows]),
    )


def _summarize(output: Path, folds: list[dict[str, Any]], data: dict[str, Any], wall_seconds: float) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for name in ("FNO2D", *ARCHITECTURE_CONTROLS):
        seed_scores = {}
        seed_parameter_scores = {}
        seed_case_scores = {}
        for seed in SEEDS:
            rows = []
            for fold in folds:
                path = output / "corrections" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "validation_predictions.npz"
                with np.load(path, allow_pickle=False) as saved:
                    rows.append({key: saved[key] for key in saved.files})
            pooled = _pooled(rows)
            seed_scores[str(seed)] = {key: pooled[key] for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")}
            seed_parameter_scores[str(seed)] = pooled["by_parameter"]
            seed_case_scores[str(seed)] = pooled["by_case"]
        metrics = [seed_scores[str(seed)] for seed in SEEDS]
        results[name] = {
            "seed_pooled_oof_scores": seed_scores,
            "pooled_oof_mean_sd_across_seeds": {
                metric: {"mean": float(np.mean([item[metric] for item in metrics])), "sd": float(np.std([item[metric] for item in metrics], ddof=1)), "values": [float(item[metric]) for item in metrics]}
                for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
            },
            "parameter_group_mean_sd_across_seeds": {
                str(group): {
                    metric: {
                        "mean": float(np.mean([seed_parameter_scores[str(seed)][str(group)][metric] for seed in SEEDS])),
                        "sd": float(np.std([seed_parameter_scores[str(seed)][str(group)][metric] for seed in SEEDS], ddof=1)),
                        "values": [float(seed_parameter_scores[str(seed)][str(group)][metric]) for seed in SEEDS],
                    }
                    for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
                }
                for group in (1, 2)
            },
            "held_case_mean_sd_across_seeds": {
                case_hash: {
                    "parameter_group": int(seed_case_scores[str(SEEDS[0])][case_hash]["parameter_group"])
                } | {
                    metric: {
                        "mean": float(np.mean([seed_case_scores[str(seed)][case_hash][metric] for seed in SEEDS])),
                        "sd": float(np.std([seed_case_scores[str(seed)][case_hash][metric] for seed in SEEDS], ddof=1)),
                        "values": [float(seed_case_scores[str(seed)][case_hash][metric]) for seed in SEEDS],
                    }
                    for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
                }
                for case_hash in seed_case_scores[str(SEEDS[0])]
            },
        }
    baseline_rows = []
    for fold in folds:
        with np.load(output / "baselines" / f"fold_{fold['fold']:02d}" / "POD_Ridge_validation_predictions.npz", allow_pickle=False) as saved:
            baseline_rows.append({key: saved[key] for key in saved.files})
    baseline = _pooled(baseline_rows)
    return {
        "status": "completed_pod_ridge_fno_residual_case_grouped_cv",
        "training_fields_sha256": data["training_fields_sha256"], "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "training_case_count": len(data["case_groups"]), "fold_count": len(folds),
        "neural_fit_count": len(folds) * len(SEEDS) * 4, "updates_per_fit": UPDATES,
        "official_test_labels_loaded": False, "fresh_solver_calls": 0, "total_wall_seconds": float(wall_seconds),
        "pod_ridge_baseline": baseline, "models": results,
        "decision": "No promotion: residual correction is screened on eight historical training cases only; internal cross-validation is not independent generalization evidence.",
    }


def _preflight(output: Path) -> dict[str, Any]:
    output = Path(output).resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("study output must remain inside the repository") from error
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    data = _load_training_only()
    references = _validate_references(data)
    folds = _folds(data)
    fit_runtimes = [
        float(json.loads((NORMALIZED_FNO_REFERENCE / "neural/reference_spectral_entry_normalized" / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8"))["training_seconds"])
        for fold in folds for seed in SEEDS
    ]
    control_times = []
    for model in ARCHITECTURE_CONTROLS:
        for fold in folds:
            for seed in SEEDS:
                metrics_path = PARITY_REFERENCE / "neural" / model / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "metrics.json"
                control_times.append(float(json.loads(metrics_path.read_text(encoding="utf-8"))["training_seconds"]))
    return {
        "status": "passed_pod_ridge_fno_residual_cv_preflight", "output": str(output),
        "training_case_count": len(data["case_groups"]), "training_field_count": len(data["fields"]),
        "fold_count": len(folds), "outer_training_cases_per_fold": 6, "outer_validation_cases_per_fold": 2,
        "seeds": list(SEEDS), "updates_per_fit": UPDATES, "neural_fit_count": len(folds) * len(SEEDS) * 4,
        "measured_fno2d_fit_minutes": sum(fit_runtimes) / 60.0,
        "measured_control_family_fit_minutes": sum(control_times) / 60.0,
        "estimate_cpu_minutes": {"low": 50, "high": 70},
        "official_test_labels_loaded": False, "fresh_solver_calls": 0,
        "references_verified": len(references), "reference_status": "all matched studies verified",
        "available_architecture_controls": list(ARCHITECTURE_CONTROLS),
    }


def _assert_metrics(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    def compare(left: Any, right: Any, path: str) -> None:
        if isinstance(right, dict):
            if not isinstance(left, dict) or set(left) != set(right):
                raise ValueError(f"metric structure mismatch {label}.{path}")
            for key in right:
                compare(left[key], right[key], f"{path}.{key}")
        elif isinstance(right, list):
            if not isinstance(left, list) or len(left) != len(right):
                raise ValueError(f"metric structure mismatch {label}.{path}")
            for index, (left_value, right_value) in enumerate(zip(left, right)):
                compare(left_value, right_value, f"{path}[{index}]")
        elif isinstance(right, (int, float)) and not isinstance(right, bool):
            if not math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"metric replay mismatch {label}.{path}")
        elif left != right:
            raise ValueError(f"metric replay mismatch {label}.{path}")

    compare(actual, expected, "validation")


def verify(output: Path, *, persist: bool = True) -> dict[str, Any]:
    output = Path(output).resolve()
    protocol_path, summary_path = output / "protocol.json", output / "summary.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = _load_training_only()
    folds = _folds(data)
    references = _validate_references(data)
    if protocol["reference_hashes"] != references:
        raise ValueError("reference study evidence changed after the experiment was registered")
    for key, current in (("training_fields_sha256", data["training_fields_sha256"]), ("training_condition_metadata_sha256", data["training_metadata_sha256"])):
        if protocol["data_contract"][key] != current:
            raise ValueError(f"data contract mismatch for {key}")
    if protocol["source_sha256"]["runner"] != _sha256_file(Path(__file__).resolve()):
        raise ValueError("runner source changed after fit; preserve the recorded source before verification")
    if protocol["source_sha256"]["fno2d_model"] != _sha256_file(ROOT / "SciML/models/operators/fno2d.py"):
        raise ValueError("FNO2D model source changed after fit")
    if protocol["fold_assignment"] != [
        {"fold": f["fold"], "training_case_hashes": f["training_case_hashes"], "validation_cases": f["validation_cases"]} for f in folds
    ]:
        raise ValueError("outer fold assignment changed")
    if protocol["training"]["seeds"] != list(SEEDS) or protocol["training"]["updates_per_fit"] != UPDATES:
        raise ValueError("registered fit budget changed")

    max_difference = 0.0
    checked = 0
    for fold in folds:
        train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
        _, audit = _fit_cross_fitted_pod_targets(data, train_rows)
        pod_model = _fit_pod_model(data["fields"][train_rows], data["initial"][train_rows], data["conditions"][train_rows])
        pod_prediction = _predict_pod(pod_model, data["initial"][validation_rows], data["conditions"][validation_rows])
        baseline_path = output / "baselines" / f"fold_{fold['fold']:02d}" / "POD_Ridge_validation_predictions.npz"
        with np.load(baseline_path, allow_pickle=False) as saved:
            baseline = {key: saved[key] for key in saved.files}
        difference = float(np.max(np.abs(baseline["prediction"] - pod_prediction)))
        max_difference = max(max_difference, difference)
        if difference > REPLAY_TOLERANCE:
            raise ValueError(f"POD/Ridge baseline replay failed at fold {fold['fold']}")
        baseline_metrics = json.loads((baseline_path.parent / "POD_Ridge_metrics.json").read_text(encoding="utf-8"))
        _assert_metrics(
            _score(
                pod_prediction, data["fields"][validation_rows], data["parameter_groups"][validation_rows],
                np.asarray(data["case_hashes"], dtype="U64")[validation_rows],
            ),
            baseline_metrics["validation"],
            f"POD/fold{fold['fold']}",
        )
        scales = _input_scalers(data, train_rows, validation_rows)
        train_flat = np.concatenate((scales["train_conditions"], scales["train_initial"].reshape(len(train_rows), -1)), axis=1)
        validation_flat = np.concatenate((scales["validation_conditions"], scales["validation_initial"].reshape(len(validation_rows), -1)), axis=1)
        for name in ("FNO2D", *ARCHITECTURE_CONTROLS):
            for seed in SEEDS:
                branch = output / "corrections" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                metrics = json.loads((branch / "metrics.json").read_text(encoding="utf-8"))
                model_path, pred_path = branch / "model.pt", branch / "validation_predictions.npz"
                state_path = branch / "training_state.pt"
                history_path = branch / "training_history.json"
                if (
                    metrics["protocol_sha256"] != _sha256_file(protocol_path)
                    or metrics["checkpoint_sha256"] != _sha256_file(model_path)
                    or metrics["validation_predictions_sha256"] != _sha256_file(pred_path)
                    or metrics["training_state_sha256"] != _sha256_file(state_path)
                    or metrics["training_history_sha256"] != _sha256_file(history_path)
                ):
                    raise ValueError(f"artifact hash mismatch for {name}, fold {fold['fold']}, seed {seed}")
                training_state = torch.load(state_path, map_location="cpu", weights_only=True)
                history = json.loads(history_path.read_text(encoding="utf-8"))
                if training_state.get("updates_completed") != UPDATES or len(history) != UPDATES:
                    raise ValueError("training-state or update-history length mismatch")
                if [int(row["update"]) for row in history] != list(range(1, UPDATES + 1)):
                    raise ValueError("training-history update sequence mismatch")
                if not all(math.isfinite(float(row["loss"])) for row in history):
                    raise ValueError("training history contains a non-finite loss")
                payload = torch.load(model_path, map_location="cpu", weights_only=True)
                torch.manual_seed(seed)
                model = _correction_model(name, train_flat.shape[1])
                model.load_state_dict(payload["state_dict"])
                if payload["seed"] != seed or payload["fold"] != fold["fold"] or payload["updates"] != UPDATES or payload["training_case_hashes"] != fold["training_case_hashes"]:
                    raise ValueError("checkpoint split metadata mismatch")
                if name == "FNO2D" and payload["config"] != asdict(CONFIG):
                    raise ValueError("FNO2D checkpoint configuration mismatch")
                if metrics.get("cross_fitted_pod_training") != audit:
                    raise ValueError("cross-fitted POD residual-target audit mismatch")
                model.eval()
                gate = -torch.expm1(-4.0 * torch.linspace(0.0, 1.0, TIME_POINTS, dtype=torch.float64)).reshape(1, 1, TIME_POINTS, 1)
                with threadpool_limits(limits=1), torch.no_grad():
                    if name == "FNO2D":
                        validation_initial = _tensor64(scales["validation_initial"])
                        validation_conditions = _tensor64(scales["validation_conditions"])
                        correction = (model(validation_initial, validation_conditions, times=torch.linspace(0, 1, TIME_POINTS, dtype=torch.float64), positions=torch.linspace(0, 1, SPACE_POINTS, dtype=torch.float64)) - validation_initial[:, :, None, :]).cpu().numpy()
                    else:
                        trunk = _coordinates(fourier=name == "fourier_feature_operator") if name != "dense_mlp" else None
                        correction = model(_tensor64(validation_flat), trunk).cpu().numpy() * gate.numpy()
                correction *= payload["residual_scale"].numpy().reshape(1, 2, 1, 1)
                replay = pod_prediction + correction
                with np.load(pred_path, allow_pickle=False) as saved:
                    stored = {key: saved[key] for key in saved.files}
                difference = float(np.max(np.abs(replay - stored["prediction"])))
                max_difference = max(max_difference, difference)
                if difference > REPLAY_TOLERANCE:
                    raise ValueError(f"checkpoint replay failed for {name}, fold {fold['fold']}, seed {seed}")
                truth = data["fields"][validation_rows]
                groups = data["parameter_groups"][validation_rows]
                hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
                actual = _score(replay, truth, groups, hashes)
                _assert_metrics(actual, metrics["validation"], f"{name}/fold{fold['fold']}/seed{seed}")
                if np.max(np.abs(replay[:, :, 0, :] - data["initial"][validation_rows])) != 0.0:
                    raise ValueError("hard entry contract failed")
                checked += 1

    recomputed = _summarize(output, folds, data, float(summary["total_wall_seconds"]))
    comparable_summary = {key: value for key, value in summary.items() if key not in {"preflight", "verification"}}
    if recomputed != comparable_summary:
        raise ValueError("pooled out-of-fold summary does not recompute")
    verification = {
        "status": "verified_pod_ridge_fno_residual_case_grouped_cv",
        "protocol_sha256": _sha256_file(protocol_path), "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "verified_neural_checkpoints": checked, "verified_outer_pod_baselines": len(folds),
        "max_replay_difference": max_difference, "replay_tolerance": REPLAY_TOLERANCE,
        "official_test_labels_loaded": False, "fresh_training_calls": 0, "fresh_solver_calls": 0,
        "inner_pod_crossfit_rebuilt": True, "pooled_oof_metrics_recomputed": True,
    }
    if checked != len(folds) * len(SEEDS) * 4:
        raise ValueError("not every correction checkpoint was replayed")
    if persist:
        _write_json(output / "verification.json", verification)
    return verification


def run(output: Path) -> dict[str, Any]:
    preflight = _preflight(output)
    data = _load_training_only()
    folds = _folds(data)
    references = _validate_references(data)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "protocol.json", _protocol(data, folds, references, output))
    protocol_sha256 = _sha256_file(output / "protocol.json")
    torch.set_num_threads(1)
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for fold in folds:
            train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
            crossfit_targets, crossfit_audit = _fit_cross_fitted_pod_targets(data, train_rows)
            pod_model, pod_validation = _fit_pod_baseline(fold, data, output)
            for name in ("FNO2D", *ARCHITECTURE_CONTROLS):
                for seed in SEEDS:
                    _fit_one(
                        name=name, seed=seed, fold=fold, data=data, output=output,
                        protocol_sha256=protocol_sha256, crossfit_targets=crossfit_targets,
                        crossfit_audit=crossfit_audit, pod_model=pod_model, pod_validation=pod_validation,
                    )
    wall_seconds = time.perf_counter() - started
    summary = _summarize(output, folds, data, wall_seconds)
    summary["preflight"] = preflight
    _write_json(output / "summary.json", summary)
    verification = verify(output, persist=True)
    summary["verification"] = verification
    _write_json(output / "summary.json", summary)
    return {
        "status": summary["status"], "output": str(output), "total_wall_seconds": wall_seconds,
        "neural_fit_count": summary["neural_fit_count"], "verified_checkpoints": verification["verified_neural_checkpoints"],
        "max_replay_difference": verification["max_replay_difference"],
        "pod_field_rmse_K": summary["pod_ridge_baseline"]["field_rmse_K"],
        "corrected_rmse_K": summary["models"]["FNO2D"]["pooled_oof_mean_sd_across_seeds"]["field_rmse_K"]["mean"],
        "fresh_solver_calls": 0, "official_test_labels_loaded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.preflight and args.verify_only:
        parser.error("--preflight and --verify-only cannot be combined")
    result = verify(args.output, persist=False) if args.verify_only else _preflight(args.output) if args.preflight else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

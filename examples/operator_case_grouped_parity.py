"""Matched case-grouped MLP, DeepONet and Fourier-feature field comparison.

This is an internal WP4 architecture comparison. It reuses the eight training
cases, exact folds and low-rank baseline from the completed FNO2D capacity
screen. It never loads historical official-test labels or calls a solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from examples.fno2d_case_cv import (
    REPLAY_TOLERANCE,
    SEEDS,
    UPDATES,
    _folds,
    _load_training_only,
    _score,
    _sha256_file,
    _write_json,
)


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "evidence/local_studies/fno2d_case_cv_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_case_grouped_parity_20261201_r2"
TIME_POINTS = 50
SPACE_POINTS = 101
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
GRADIENT_CLIP = 1.0
HIDDEN = 128
LATENT = 64
FOURIER_BANDS = (1, 2, 4, 8, 16)


class DenseFieldMLP(nn.Module):
    """Fixed-grid field regressor from conditions and the observed entry field."""

    def __init__(self, input_dim: int, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * TIME_POINTS * SPACE_POINTS),
        )
        self.double()

    def forward(self, branch_input: torch.Tensor, trunk: torch.Tensor | None = None) -> torch.Tensor:
        return self.network(branch_input).reshape(-1, 2, TIME_POINTS, SPACE_POINTS)


class BranchTrunkOperator(nn.Module):
    """End-to-end field operator with a learned or Fourier-feature trunk."""

    def __init__(self, input_dim: int, *, fourier_trunk: bool, hidden: int = HIDDEN, latent: int = LATENT) -> None:
        super().__init__()
        self.fourier_trunk = bool(fourier_trunk)
        trunk_input_dim = 3 + (4 * len(FOURIER_BANDS) if fourier_trunk else 0)
        self.branch = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * latent),
        )
        self.trunk = nn.Sequential(
            nn.Linear(trunk_input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent),
        )
        self.double()

    def forward(self, branch_input: torch.Tensor, trunk_features: torch.Tensor) -> torch.Tensor:
        branch = self.branch(branch_input).reshape(-1, 2, LATENT)
        encoded_trunk = self.trunk(trunk_features)
        # The trunk tensor is [channel, grid point, feature]. Pair each branch
        # channel with its matching coordinate-channel basis.
        values = torch.einsum("bcl,cgl->bcg", branch, encoded_trunk)
        return values.reshape(-1, 2, TIME_POINTS, SPACE_POINTS)


MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "dense_mlp": {"family": "fully connected fixed-grid field regressor", "hidden": HIDDEN},
    "deeponet": {"family": "end-to-end branch-trunk neural operator", "hidden": HIDDEN, "latent": LATENT},
    "fourier_feature_operator": {
        "family": "end-to-end branch-trunk operator with Fourier coordinate features",
        "hidden": HIDDEN,
        "latent": LATENT,
        "fourier_bands": list(FOURIER_BANDS),
    },
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _make_model(name: str, input_dim: int) -> nn.Module:
    if name == "dense_mlp":
        return DenseFieldMLP(input_dim, int(MODEL_CONFIGS[name]["hidden"]))
    if name == "deeponet":
        return BranchTrunkOperator(input_dim, fourier_trunk=False)
    if name == "fourier_feature_operator":
        return BranchTrunkOperator(input_dim, fourier_trunk=True)
    raise KeyError(name)


def _parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _torch64(value: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float64)


def _inputs(
    train_initial: np.ndarray,
    validation_initial: np.ndarray,
    train_conditions: np.ndarray,
    validation_conditions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    condition_mean = train_conditions.mean(axis=0)
    condition_scale = train_conditions.std(axis=0)
    condition_scale = np.where(condition_scale > 0.0, condition_scale, 1.0)
    entry_mean = train_initial.mean(axis=(0, 2), keepdims=True)
    entry_scale = train_initial.std(axis=(0, 2), keepdims=True)
    entry_scale = np.where(entry_scale > 1e-8, entry_scale, 1.0)
    normalized_train_entry = (train_initial - entry_mean) / entry_scale
    normalized_validation_entry = (validation_initial - entry_mean) / entry_scale
    normalized_train_conditions = (train_conditions - condition_mean) / condition_scale
    normalized_validation_conditions = (validation_conditions - condition_mean) / condition_scale
    train = np.concatenate(
        (normalized_train_conditions, normalized_train_entry.reshape(len(train_initial), -1)), axis=1
    )
    validation = np.concatenate(
        (normalized_validation_conditions, normalized_validation_entry.reshape(len(validation_initial), -1)), axis=1
    )
    return train, validation, {
        "condition_mean": condition_mean,
        "condition_scale": condition_scale,
        "entry_mean": entry_mean,
        "entry_scale": entry_scale,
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
    return _torch64(np.stack(channels, axis=0))


def _prediction(
    model: nn.Module,
    branch_input: torch.Tensor,
    initial: np.ndarray,
    target_scale: np.ndarray,
    trunk: torch.Tensor | None,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        residual_normalized = model(branch_input, trunk).cpu().numpy()
    times = np.linspace(0.0, 1.0, TIME_POINTS, dtype=np.float64)
    gate = -np.expm1(-4.0 * times).reshape(1, 1, TIME_POINTS, 1)
    return initial[:, :, None, :] + gate * residual_normalized * target_scale.reshape(1, 2, 1, 1)


def _fit_one(
    *, name: str, seed: int, fold: dict[str, Any], data: dict[str, Any], output: Path, protocol_sha256: str
) -> dict[str, Any]:
    train_rows = fold["training_rows"]
    validation_rows = fold["validation_rows"]
    train_fields = data["fields"][train_rows]
    train_initial = data["initial"][train_rows]
    validation_initial = data["initial"][validation_rows]
    train_conditions = data["conditions"][train_rows]
    validation_conditions = data["conditions"][validation_rows]
    train_input, validation_input, scaler = _inputs(
        train_initial, validation_initial, train_conditions, validation_conditions
    )
    target_scale = np.sqrt(
        np.mean(np.square(train_fields - train_initial[:, :, None, :]), axis=(0, 2, 3))
    ).clip(min=0.1)
    target = _torch64((train_fields - train_initial[:, :, None, :]) / target_scale.reshape(1, 2, 1, 1))
    times = torch.linspace(0.0, 1.0, TIME_POINTS, dtype=torch.float64)
    gate = -torch.expm1(-4.0 * times).reshape(1, 1, TIME_POINTS, 1)
    train_tensor = _torch64(train_input)
    validation_tensor = _torch64(validation_input)
    trunk = _coordinates(fourier=name == "fourier_feature_operator") if name != "dense_mlp" else None

    torch.manual_seed(seed)
    model = _make_model(name, train_input.shape[1])
    parameter_count = _parameter_count(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history: list[dict[str, float]] = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.train()
        for update in range(UPDATES):
            optimizer.zero_grad(set_to_none=True)
            residual_normalized = model(train_tensor, trunk)
            loss = torch.mean((gate * residual_normalized - target) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss in {name}, fold {fold['fold']}, seed {seed}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRADIENT_CLIP, error_if_nonfinite=True
            )
            optimizer.step()
            history.append(
                {"update": update + 1, "loss": float(loss.detach()), "gradient_norm_before_clip": float(gradient_norm)}
            )
    training_seconds = time.perf_counter() - started

    prediction = _prediction(
        model, validation_tensor, validation_initial, target_scale, trunk
    )
    branch_dir = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
    branch_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = branch_dir / "model.pt"
    torch.save(
        {
            "schema": "operator_case_grouped_parity_v1",
            "model": name,
            "model_config": MODEL_CONFIGS[name],
            "state_dict": model.state_dict(),
            "scalers": {key: _torch64(value) for key, value in scaler.items()},
            "target_scale": _torch64(target_scale),
            "seed": seed,
            "fold": fold["fold"],
            "updates": UPDATES,
            "input_dim": int(train_input.shape[1]),
        },
        checkpoint,
    )
    torch.save(
        {
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "updates_completed": UPDATES,
            "last_training_loss": history[-1]["loss"],
        },
        branch_dir / "training_state.pt",
    )
    _write_json(branch_dir / "training_history.json", history)
    groups = data["parameter_groups"][validation_rows]
    case_hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
    truth = data["fields"][validation_rows]
    replay_model = _make_model(name, train_input.shape[1])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    replay_model.load_state_dict(payload["state_dict"])
    _, replay_input, _ = _inputs(
        train_initial,
        validation_initial,
        train_conditions,
        validation_conditions,
    )
    replay = _prediction(replay_model, _torch64(replay_input), validation_initial, target_scale, trunk)
    replay_difference = float(np.max(np.abs(replay - prediction)))
    if replay_difference > REPLAY_TOLERANCE:
        raise RuntimeError(f"checkpoint replay failed for {name}, fold {fold['fold']}, seed {seed}")
    np.savez_compressed(
        branch_dir / "validation_predictions.npz",
        prediction=prediction,
        truth=truth,
        parameter_group=groups,
        case_sha256=case_hashes,
        stage=data["stages"][validation_rows],
        cycle=data["cycles"][validation_rows],
    )
    metrics = {
        "status": "completed_case_grouped_operator_fit",
        "model": name,
        "fold": fold["fold"],
        "seed": seed,
        "updates": UPDATES,
        "training_seconds": training_seconds,
        "parameter_count": parameter_count,
        "training_case_hashes": fold["training_case_hashes"],
        "validation_cases": fold["validation_cases"],
        "validation": _score(prediction, truth, groups, case_hashes),
        "training_loss_first": history[0]["loss"],
        "training_loss_last": history[-1]["loss"],
        "checkpoint_sha256": _sha256_file(checkpoint),
        "checkpoint_replay_max_abs_difference": replay_difference,
        "protocol_sha256": protocol_sha256,
        "fresh_solver_calls": 0,
    }
    _write_json(branch_dir / "metrics.json", metrics)
    return metrics


def _pooled(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    return _score(
        np.concatenate([row["prediction"] for row in rows], axis=0),
        np.concatenate([row["truth"] for row in rows], axis=0),
        np.concatenate([row["parameter_group"] for row in rows], axis=0),
        np.concatenate([row["case_sha256"].astype(str) for row in rows], axis=0),
    )


def _summary(output: Path, data: dict[str, Any], folds: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for name in MODEL_CONFIGS:
        seed_results: dict[str, Any] = {}
        param_results: dict[str, Any] = {}
        parameter_count: int | None = None
        for seed in SEEDS:
            rows = []
            for fold in folds:
                directory = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                with np.load(directory / "validation_predictions.npz", allow_pickle=False) as archive:
                    rows.append({key: archive[key] for key in archive.files})
                metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                parameter_count = int(metrics["parameter_count"])
            pooled = _pooled(rows)
            seed_results[str(seed)] = {
                key: pooled[key] for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
            }
            param_results[str(seed)] = pooled["by_parameter"]
        score_fields = ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
        aggregate = {
            metric: {
                "mean": float(np.mean([seed_results[str(seed)][metric] for seed in SEEDS])),
                "sd": float(np.std([seed_results[str(seed)][metric] for seed in SEEDS], ddof=1)),
                "values": [float(seed_results[str(seed)][metric]) for seed in SEEDS],
            }
            for metric in score_fields
        }
        group_summary = {}
        for group in (1, 2):
            group_summary[str(group)] = {}
            for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K"):
                values = [float(param_results[str(seed)][str(group)][metric]) for seed in SEEDS]
                group_summary[str(group)][metric] = {
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "values": values,
                }
        models[name] = {
            "family": MODEL_CONFIGS[name]["family"],
            "trainable_parameters": parameter_count,
            "seed_pooled_oof_scores": seed_results,
            "pooled_oof_mean_sd_across_seeds": aggregate,
            "parameter_group_mean_sd_across_seeds": group_summary,
        }

    reference_summary = json.loads((REFERENCE / "summary.json").read_text(encoding="utf-8"))
    reference_fno = reference_summary["models"]["reference_spectral"]["pooled_oof_mean_sd_across_seeds"]
    for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K"):
        models["FNO2D_reference"] = {
            "family": "regular-grid space-time Fourier neural operator (existing matched-fold result)",
            "trainable_parameters": 93650,
            "pooled_oof_mean_sd_across_seeds": reference_fno,
        }
        break
    baselines = reference_summary["baselines"]
    return {
        "status": "completed_case_grouped_operator_parity",
        "protocol_sha256": _sha256_file(output / "protocol.json"),
        "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "training_case_count": 8,
        "fold_count": len(folds),
        "neural_fit_count": len(MODEL_CONFIGS) * len(folds) * len(SEEDS),
        "updates_per_fit": UPDATES,
        "official_test_labels_loaded": False,
        "fresh_solver_calls": 0,
        "models": models,
        "matched_baselines_from_reference_screen": {
            name: value for name, value in baselines.items()
        },
        "reference_fno2d_study": {
            "protocol_sha256": reference_summary["protocol_sha256"],
            "summary_sha256": _sha256_file(REFERENCE / "summary.json"),
            "verification_sha256": _sha256_file(REFERENCE / "verification.json"),
        },
        "total_wall_seconds": float(wall_seconds),
        "decision": "Internal architecture comparison only; no checkpoint is promoted because the cohort contains eight cases and no untouched confirmation set remains.",
    }


def _protocol(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    reference_protocol = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    reference_verification = json.loads((REFERENCE / "verification.json").read_text(encoding="utf-8"))
    if reference_verification["status"] != "verified_fno2d_case_group_capacity_cv":
        raise ValueError("reference FNO2D study has not passed replay verification")
    if reference_verification["training_fields_sha256"] != data["training_fields_sha256"]:
        raise ValueError("reference FNO2D study uses a different training field archive")
    current_fold_view = [
        {"fold": fold["fold"], "training_case_hashes": fold["training_case_hashes"], "validation_cases": fold["validation_cases"]}
        for fold in folds
    ]
    if current_fold_view != reference_protocol["fold_assignment"]:
        raise ValueError("current case folds differ from the verified FNO2D reference folds")
    return {
        "status": "prepared_case_grouped_operator_parity",
        "purpose": "Matched architecture comparison on the existing eight-case training cohort; internal screening only.",
        "data_contract": {
            "training_field_count": 32,
            "training_case_count": 8,
            "parameter_group_case_counts": {"1": 4, "2": 4},
            "training_fields_sha256": data["training_fields_sha256"],
            "training_condition_metadata_sha256": data["training_metadata_sha256"],
            "official_test_labels_loaded": False,
            "physical_solver_calls": 0,
        },
        "reference_fno2d_study": {
            "path": str(REFERENCE.relative_to(ROOT)).replace("\\", "/"),
            "protocol_sha256": _sha256_file(REFERENCE / "protocol.json"),
            "summary_sha256": _sha256_file(REFERENCE / "summary.json"),
            "verification_sha256": _sha256_file(REFERENCE / "verification.json"),
            "reference_status": reference_verification["status"],
        },
        "fold_assignment": current_fold_view,
        "evaluation": {
            "design": "Exact four balanced complete-case folds used by the verified FNO2D screen.",
            "training_validation_case_overlap": False,
            "scaler_fit_role": "training cases within each fold only",
            "primary_metric": "pooled out-of-fold full-field RMSE across both channels and all time-space nodes",
            "strata": ["Parameter 1", "Parameter 2", "SMA", "HTF", "held-out case"],
            "entry_contract": "observed entry field is passed to each model and hard-preserved by a shared time gate",
            "promotion_permitted": False,
        },
        "models": {
            name: {
                **config,
                "parameters_per_fit": _parameter_count(_make_model(name, 213)),
                "input": "11 normalized conditions plus 202 normalized entry-field values",
                "target": "channel-scaled residual field with exact zero correction at local time zero",
            }
            for name, config in MODEL_CONFIGS.items()
        },
        "training": {
            "seeds": list(SEEDS),
            "updates_per_fit": UPDATES,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip_norm": GRADIENT_CLIP,
            "batching": "full-batch training rows within each fold",
            "dtype": "CPU float64",
            "scale_definition": "condition and entry-field scales use only fold training rows; residual channel scales use only fold training fields",
        },
        "source_sha256": {
            "runner": _sha256_file(Path(__file__).resolve()),
            "reference_runner": _sha256_file(ROOT / "examples/fno2d_case_cv.py"),
            "fno2d_reference_model_source": _sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
            "training_fields_archive": data["training_fields_sha256"],
            "reference_protocol": _sha256_file(REFERENCE / "protocol.json"),
        },
        "selection_rule": "Describe all candidates and retain negative results; the internal fold winner is not eligible for promotion or deployment claims.",
    }


def _verify_existing(output: Path, *, persist: bool) -> dict[str, Any]:
    data = _load_training_only()
    folds = _folds(data)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if protocol["data_contract"]["training_fields_sha256"] != data["training_fields_sha256"]:
        raise ValueError("training field archive changed since protocol creation")
    protocol_sha = _sha256_file(output / "protocol.json")
    max_difference = 0.0
    verified = 0
    for name in MODEL_CONFIGS:
        for fold in folds:
            train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
            train_input, validation_input, _ = _inputs(
                data["initial"][train_rows],
                data["initial"][validation_rows],
                data["conditions"][train_rows],
                data["conditions"][validation_rows],
            )
            target_scale = np.sqrt(
                np.mean(
                    np.square(data["fields"][train_rows] - data["initial"][train_rows, :, None, :]),
                    axis=(0, 2, 3),
                )
            ).clip(min=0.1)
            trunk = _coordinates(fourier=name == "fourier_feature_operator") if name != "dense_mlp" else None
            validation_tensor = _torch64(validation_input)
            truth = data["fields"][validation_rows]
            groups = data["parameter_groups"][validation_rows]
            hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
            for seed in SEEDS:
                directory = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                checkpoint = directory / "model.pt"
                if metrics["protocol_sha256"] != protocol_sha or metrics["checkpoint_sha256"] != _sha256_file(checkpoint):
                    raise ValueError(f"provenance mismatch for {name}, fold {fold['fold']}, seed {seed}")
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if payload["model"] != name or payload["fold"] != fold["fold"] or payload["seed"] != seed:
                    raise ValueError("checkpoint model/fold/seed metadata mismatch")
                model = _make_model(name, int(payload["input_dim"]))
                model.load_state_dict(payload["state_dict"])
                prediction = _prediction(model, validation_tensor, data["initial"][validation_rows], target_scale, trunk)
                with np.load(directory / "validation_predictions.npz", allow_pickle=False) as archive:
                    saved = archive["prediction"]
                    if not np.array_equal(archive["truth"], truth):
                        raise ValueError("saved validation targets differ from this fold's training archive")
                    if not np.array_equal(archive["parameter_group"], groups) or not np.array_equal(archive["case_sha256"].astype(str), hashes):
                        raise ValueError("saved validation group/case assignment differs from this fold")
                difference = float(np.max(np.abs(prediction - saved)))
                max_difference = max(max_difference, difference)
                if difference > REPLAY_TOLERANCE:
                    raise ValueError(f"exact checkpoint replay failed for {name}, fold {fold['fold']}, seed {seed}")
                replay_metrics = _score(prediction, truth, groups, hashes)
                for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K"):
                    if not math.isclose(float(replay_metrics[key]), float(metrics["validation"][key]), rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError(f"metric replay mismatch for {name}/{fold['fold']}/{seed}/{key}")
                verified += 1
    report = {
        "status": "verified_case_grouped_operator_parity",
        "protocol_sha256": protocol_sha,
        "training_fields_sha256": data["training_fields_sha256"],
        "verified_neural_checkpoints": verified,
        "max_replay_difference": max_difference,
        "replay_tolerance": REPLAY_TOLERANCE,
        "official_test_labels_loaded": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    expected = len(MODEL_CONFIGS) * len(folds) * len(SEEDS)
    if verified != expected:
        raise ValueError(f"verification covered {verified} checkpoints; expected {expected}")
    if persist:
        _write_json(output / "verification.json", report)
    return report


def _preflight(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"output exists; refusing to overwrite: {output}")
    data = _load_training_only()
    folds = _folds(data)
    protocol = _protocol(data, folds)
    return {
        "status": "passed_case_grouped_operator_parity_preflight",
        "output": str(output),
        "training_cases": 8,
        "folds": len(folds),
        "models": {name: item["parameters_per_fit"] for name, item in protocol["models"].items()},
        "neural_fit_count": len(MODEL_CONFIGS) * len(folds) * len(SEEDS),
        "updates_per_fit": UPDATES,
        "official_test_labels_loaded": False,
        "fresh_solver_calls": 0,
        "reference_reference_replay_verified": True,
    }


def run(output: Path) -> dict[str, Any]:
    preflight = _preflight(output)
    data = _load_training_only()
    folds = _folds(data)
    output.mkdir(parents=True, exist_ok=False)
    protocol = _protocol(data, folds)
    _write_json(output / "protocol.json", protocol)
    protocol_sha = _sha256_file(output / "protocol.json")
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for fold in folds:
            for name in MODEL_CONFIGS:
                for seed in SEEDS:
                    _fit_one(
                        name=name,
                        seed=seed,
                        fold=fold,
                        data=data,
                        output=output,
                        protocol_sha256=protocol_sha,
                    )
    wall_seconds = time.perf_counter() - started
    summary = _summary(output, data, folds, wall_seconds)
    summary["preflight"] = preflight
    _write_json(output / "summary.json", summary)
    verification = _verify_existing(output, persist=True)
    summary["verification"] = verification
    _write_json(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "total_wall_seconds": wall_seconds,
        "neural_fit_count": summary["neural_fit_count"],
        "verified_neural_checkpoints": verification["verified_neural_checkpoints"],
        "max_replay_difference": verification["max_replay_difference"],
        "output": str(output),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("study output must remain inside the repository workspace") from error
    if args.preflight and args.verify_only:
        parser.error("--preflight and --verify-only cannot be used together")
    if args.preflight:
        result = _preflight(output)
    elif args.verify_only:
        result = _verify_existing(output, persist=False)
    else:
        result = run(output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

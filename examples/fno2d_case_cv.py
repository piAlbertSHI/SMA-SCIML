"""Run and audit a case-grouped, parameter-balanced FNO2D capacity screen.

Only the eight cases assigned to the historical training split are loaded.
The reserved test field array is never accessed. The screen is exploratory and
cannot promote a model or support transfer claims.
"""

from __future__ import annotations

import argparse
import hashlib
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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_case_cv_20261201_r1"
SEEDS = (20261121, 20261122, 20261123)
UPDATES = 150
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
GRADIENT_CLIP = 1.0
POD_RANK = 16
POD_ALPHA = 1.0
REPLAY_TOLERANCE = 1e-12

CANDIDATES: dict[str, dict[str, int]] = {
    "compact_spectral": {"width": 8, "modes_time": 4, "modes_space": 6, "layers": 2},
    "intermediate_spectral": {"width": 12, "modes_time": 5, "modes_space": 8, "layers": 2},
    "reference_spectral": {"width": 16, "modes_time": 6, "modes_space": 10, "layers": 3},
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _case_hash(case_id: str) -> str:
    return _sha256_bytes(case_id.encode("utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _load_training_only() -> dict[str, Any]:
    """Read training fields and training-case controls, never test field labels."""
    state_path = ROOT / "data/historical12_state.npz"
    train_path = ROOT / "data/historical12_training_fields.npz"
    with np.load(state_path, allow_pickle=False) as state, np.load(train_path, allow_pickle=False) as train:
        state_case_ids = [str(value) for value in state["case_ids"].tolist()]
        state_case_lookup = {case_id: index for index, case_id in enumerate(state_case_ids)}
        train_case_ids = [str(value) for value in train["case_ids"].tolist()]
        stages = np.asarray(train["stage"], dtype=np.int64)
        cycles = np.asarray(train["cycle"], dtype=np.int64)
        fields = np.asarray(train["truth"], dtype=np.float64)
        controls = np.stack(
            [np.asarray(state["control"][state_case_lookup[case_id]], dtype=np.float64) for case_id in train_case_ids]
        )

    if not train_case_ids:
        raise ValueError("training field archive is empty")
    if fields.ndim != 4 or fields.shape[1:] != (2, 50, 101):
        raise ValueError(f"unexpected training field shape: {fields.shape}")
    if len(fields) != len(train_case_ids) or controls.shape != (len(fields), 9):
        raise ValueError("training rows, case IDs and controls do not align")
    if stages.shape != (len(fields),) or cycles.shape != (len(fields),):
        raise ValueError("training stage/cycle vectors do not align with fields")
    if not np.isfinite(fields).all() or not np.isfinite(controls).all():
        raise ValueError("training fields or controls contain non-finite values")
    if not np.isin(stages, (2, 4)).all() or not np.isin(cycles, (1, 2)).all():
        raise ValueError("training snapshot contains an unexpected stage or cycle")

    parameter_code = controls[:, 5:7]
    if not np.isin(parameter_code, (0.0, 1.0)).all() or not np.all(parameter_code.sum(axis=1) == 1.0):
        raise ValueError("the two archived Parameter groups are not encoded as exclusive one-hot controls")
    parameter_groups = np.where(parameter_code[:, 0] == 1.0, 1, 2).astype(np.int64)
    conditions = np.concatenate((controls, np.column_stack((stages == 2, stages == 4)).astype(np.float64)), axis=1)
    if conditions.shape[1] != 11:
        raise ValueError("unexpected condition width")

    unique_case_ids = list(dict.fromkeys(train_case_ids))
    case_groups: dict[str, int] = {}
    for case_id in unique_case_ids:
        rows = np.asarray([candidate == case_id for candidate in train_case_ids])
        groups = np.unique(parameter_groups[rows])
        if len(groups) != 1 or int(rows.sum()) != 4:
            raise ValueError("every training case must have four fields and one Parameter group")
        observed_stage_cycle_pairs = set(zip(cycles[rows].tolist(), stages[rows].tolist()))
        if observed_stage_cycle_pairs != {(1, 2), (1, 4), (2, 2), (2, 4)}:
            raise ValueError("each case must cover both exchange stages and both cycles")
        case_groups[case_id] = int(groups[0])
    counts = {group: sum(value == group for value in case_groups.values()) for group in (1, 2)}
    if counts != {1: 4, 2: 4} or len(unique_case_ids) != 8 or len(fields) != 32:
        raise ValueError(f"expected eight balanced training cases and 32 fields, observed {counts}")

    metadata_rows = []
    for index, case_id in enumerate(train_case_ids):
        metadata_rows.append(
            {
                "case_sha256": _case_hash(case_id),
                "parameter_group": int(parameter_groups[index]),
                "stage": int(stages[index]),
                "cycle": int(cycles[index]),
                "control": controls[index].tolist(),
            }
        )
    metadata_json = json.dumps(metadata_rows, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return {
        "fields": fields,
        "initial": fields[:, :, 0, :],
        "conditions": conditions,
        "case_ids": train_case_ids,
        "case_hashes": [_case_hash(case_id) for case_id in train_case_ids],
        "parameter_groups": parameter_groups,
        "case_groups": case_groups,
        "stages": stages,
        "cycles": cycles,
        "training_fields_sha256": _sha256_file(train_path),
        "training_metadata_sha256": _sha256_bytes(metadata_json),
    }


def _folds(data: dict[str, Any]) -> list[dict[str, Any]]:
    cases_by_group = {
        group: [case_id for case_id in dict.fromkeys(data["case_ids"]) if data["case_groups"][case_id] == group]
        for group in (1, 2)
    }
    for cases in cases_by_group.values():
        cases.sort(key=lambda case_id: data["case_ids"].index(case_id))
    if len(cases_by_group[1]) != 4 or len(cases_by_group[2]) != 4:
        raise ValueError("balanced four-fold design requires four training cases per Parameter group")

    result = []
    for index, (group1_case, group2_case) in enumerate(zip(cases_by_group[1], cases_by_group[2]), start=1):
        validation_case_ids = (group1_case, group2_case)
        validation_rows = np.asarray([case_id in validation_case_ids for case_id in data["case_ids"]])
        training_rows = ~validation_rows
        if np.any(
            np.isin(np.asarray(data["case_ids"])[training_rows], np.asarray(validation_case_ids))
        ) or set(data["parameter_groups"][validation_rows].tolist()) != {1, 2}:
            raise ValueError("case-level fold separation or group balance failed")
        result.append(
            {
                "fold": index,
                "training_rows": np.flatnonzero(training_rows),
                "validation_rows": np.flatnonzero(validation_rows),
                "training_case_hashes": sorted({_case_hash(case_id) for case_id in np.asarray(data["case_ids"])[training_rows]}),
                "validation_cases": [
                    {"parameter_group": data["case_groups"][case_id], "case_sha256": _case_hash(case_id)}
                    for case_id in validation_case_ids
                ],
            }
        )
        if len(result[-1]["training_rows"]) != 24 or len(result[-1]["validation_rows"]) != 8:
            raise ValueError("each fold must train on six cases and validate on two complete cases")
    return result


def _config(name: str) -> FNO2DConfig:
    dimensions = CANDIDATES[name]
    return FNO2DConfig(**dimensions, condition_dim=11, output_channels=2)


def _parameter_count(config: FNO2DConfig) -> int:
    return int(SpaceTimeFNO2d(config).parameter_report()["trainable"])


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)))))


def _score(
    prediction: np.ndarray,
    truth: np.ndarray,
    parameter_groups: np.ndarray,
    case_hashes: list[str] | np.ndarray,
) -> dict[str, Any]:
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    groups = np.asarray(parameter_groups, dtype=np.int64)
    hashes = np.asarray(case_hashes).astype(str)
    if prediction.shape != truth.shape or prediction.ndim != 4 or prediction.shape[1] != 2:
        raise ValueError("prediction and truth must align as [rows, two channels, time, space]")
    if len(groups) != len(prediction) or len(hashes) != len(prediction):
        raise ValueError("score metadata does not align with prediction rows")
    result: dict[str, Any] = {
        "field_rmse_K": _rmse(prediction, truth),
        "sma_rmse_K": _rmse(prediction[:, 0], truth[:, 0]),
        "htf_rmse_K": _rmse(prediction[:, 1], truth[:, 1]),
        "by_parameter": {},
        "by_case": {},
    }
    for group in (1, 2):
        mask = groups == group
        if not np.any(mask):
            raise ValueError(f"validation set is missing Parameter {group}")
        result["by_parameter"][str(group)] = {
            "field_rmse_K": _rmse(prediction[mask], truth[mask]),
            "sma_rmse_K": _rmse(prediction[mask, 0], truth[mask, 0]),
            "htf_rmse_K": _rmse(prediction[mask, 1], truth[mask, 1]),
        }
    for case_hash in dict.fromkeys(hashes.tolist()):
        mask = hashes == case_hash
        result["by_case"][case_hash] = {
            "parameter_group": int(np.unique(groups[mask])[0]),
            "field_rmse_K": _rmse(prediction[mask], truth[mask]),
            "sma_rmse_K": _rmse(prediction[mask, 0], truth[mask, 0]),
            "htf_rmse_K": _rmse(prediction[mask, 1], truth[mask, 1]),
        }
    result["entry_max_abs_error_K"] = float(np.max(np.abs(prediction[:, :, 0, :] - truth[:, :, 0, :])))
    return result


def _fit_pod_ridge(
    train_fields: np.ndarray,
    train_initial: np.ndarray,
    train_conditions: np.ndarray,
    validation_initial: np.ndarray,
    validation_conditions: np.ndarray,
) -> np.ndarray:
    train_inputs = np.concatenate((train_initial.reshape(len(train_initial), -1), train_conditions), axis=1)
    validation_inputs = np.concatenate((validation_initial.reshape(len(validation_initial), -1), validation_conditions), axis=1)
    residual = (train_fields - train_initial[:, :, None, :]).reshape(len(train_fields), -1)
    residual_mean = residual.mean(axis=0)
    centered = residual - residual_mean
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    rank = min(POD_RANK, len(train_fields) - 1, basis.shape[0])
    basis = basis[:rank]
    coefficients = centered @ basis.T
    input_scaler = StandardScaler().fit(train_inputs)
    coefficient_scaler = StandardScaler().fit(coefficients)
    regressor = Ridge(alpha=POD_ALPHA).fit(
        input_scaler.transform(train_inputs), coefficient_scaler.transform(coefficients)
    )
    predicted_coefficients = coefficient_scaler.inverse_transform(
        regressor.predict(input_scaler.transform(validation_inputs))
    )
    predicted_residual = (residual_mean + predicted_coefficients @ basis).reshape(
        len(validation_initial), *train_fields.shape[1:]
    )
    time_grid = np.linspace(0.0, 1.0, train_fields.shape[2], dtype=np.float64)
    gate = -np.expm1(-4.0 * time_grid)
    return validation_initial[:, :, None, :] + gate[None, None, :, None] * predicted_residual


def _protocol(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    config_reports = {
        name: {**dimensions, "condition_dim": 11, "output_channels": 2, "trainable_parameters": _parameter_count(_config(name))}
        for name, dimensions in CANDIDATES.items()
    }
    return {
        "status": "prepared_fno2d_case_group_capacity_cv",
        "purpose": "Internal architecture-capacity selection using only the eight cases in the training archive split.",
        "data_contract": {
            "training_field_count": 32,
            "training_case_count": 8,
            "fields_per_case": 4,
            "parameter_group_case_counts": {"1": 4, "2": 4},
            "training_fields_sha256": data["training_fields_sha256"],
            "training_condition_metadata_sha256": data["training_metadata_sha256"],
            "official_test_labels_loaded": False,
            "official_test_labels_used_for_selection": False,
            "physical_solver_calls": 0,
        },
        "fold_assignment": [
            {
                "fold": fold["fold"],
                "training_case_hashes": fold["training_case_hashes"],
                "validation_cases": fold["validation_cases"],
            }
            for fold in folds
        ],
        "evaluation": {
            "design": "Four fixed case-grouped folds; each fold holds one complete case from Parameter 1 and one from Parameter 2.",
            "training_validation_case_overlap": False,
            "scaler_fit_role": "training cases within each fold only",
            "primary_metric": "pooled out-of-fold full-field RMSE across both channels and the recorded time-space grid",
            "required_strata": ["Parameter 1", "Parameter 2", "SMA channel", "HTF channel", "held-out case"],
            "entry_contract": "exact stage-entry field at local time zero",
            "official_test_cohort_replayed": False,
            "promotion_permitted": False,
        },
        "models": {
            "neural_candidates": config_reports,
            "classical_baselines": {
                "POD_Ridge": {"rank": POD_RANK, "ridge_alpha": POD_ALPHA},
                "persistence": "repeat the observed entry field over local time",
            },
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
            "estimated_cpu_minutes": {"low": 60, "high": 75},
            "estimate_basis": "Prior 150-update 32-field fits took 124–128 seconds; each new fit uses 24 training fields, with 36 neural fits and four inexpensive POD/Ridge fits.",
        },
        "source_sha256": {
            "training_runner": _sha256_file(Path(__file__).resolve()),
            "fno2d_model": _sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
            "training_fields_archive": data["training_fields_sha256"],
        },
        "selection_rule": "Report the candidate with lowest pooled internal out-of-fold field RMSE; a screen winner remains research-only because the official test cohort is not reopened and independent data are absent.",
    }


def _to_torch(value: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float64)


def _fit_fno(
    *,
    name: str,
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
    train_conditions = data["conditions"][train_rows]
    validation_conditions = data["conditions"][validation_rows]
    condition_mean = train_conditions.mean(axis=0)
    condition_scale = train_conditions.std(axis=0)
    condition_scale = np.where(condition_scale > 0.0, condition_scale, 1.0)
    normalized_train_conditions = (train_conditions - condition_mean) / condition_scale
    normalized_validation_conditions = (validation_conditions - condition_mean) / condition_scale
    target_scale = np.sqrt(
        np.mean(np.square(train_fields - train_initial[:, :, None, :]), axis=(0, 2, 3))
    ).clip(min=0.1)

    config = _config(name)
    torch.manual_seed(seed)
    model = SpaceTimeFNO2d(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    initial_tensor = _to_torch(train_initial)
    condition_tensor = _to_torch(normalized_train_conditions)
    target_tensor = _to_torch(train_fields)
    target_scale_tensor = _to_torch(target_scale).view(1, 2, 1, 1)
    history = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.train()
        for update in range(UPDATES):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(initial_tensor, condition_tensor, times=times, positions=positions)
            loss = (((prediction - target_tensor) / target_scale_tensor) ** 2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss in {name}, fold {fold['fold']}, seed {seed}")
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
    validation_initial_tensor = _to_torch(validation_initial)
    validation_condition_tensor = _to_torch(normalized_validation_conditions)
    with torch.no_grad():
        prediction_tensor = model(
            validation_initial_tensor,
            validation_condition_tensor,
            times=times,
            positions=positions,
        )
    prediction = prediction_tensor.detach().cpu().numpy()

    branch_dir = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
    branch_dir.mkdir(parents=True, exist_ok=False)
    model_path = branch_dir / "model.pt"
    torch.save(
        {
            "schema": "fno2d_case_cv_v1",
            "config": asdict(config),
            "state_dict": model.state_dict(),
            "condition_mean": torch.as_tensor(condition_mean, dtype=torch.float64),
            "condition_scale": torch.as_tensor(condition_scale, dtype=torch.float64),
            "target_scale": torch.as_tensor(target_scale, dtype=torch.float64),
            "seed": seed,
            "fold": fold["fold"],
            "updates": UPDATES,
        },
        model_path,
    )
    torch.save(
        {
            "schema": "fno2d_case_cv_training_state_v1",
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "updates_completed": UPDATES,
            "last_training_loss": history[-1]["loss"],
        },
        branch_dir / "training_state.pt",
    )
    _write_json(branch_dir / "training_history.json", history)

    truth = data["fields"][validation_rows]
    groups = data["parameter_groups"][validation_rows]
    case_hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
    metrics = {
        "status": "completed_fno2d_case_group_cv_fit",
        "model": name,
        "fold": fold["fold"],
        "seed": seed,
        "updates": UPDATES,
        "training_seconds": training_seconds,
        "parameter_count": _parameter_count(config),
        "training_case_hashes": fold["training_case_hashes"],
        "validation_cases": fold["validation_cases"],
        "validation": _score(prediction, truth, groups, case_hashes),
        "training_loss_first": history[0]["loss"],
        "training_loss_last": history[-1]["loss"],
        "checkpoint_replay_max_abs_difference": None,
        "checkpoint_sha256": _sha256_file(model_path),
        "protocol_sha256": protocol_sha256,
        "fresh_solver_calls": 0,
    }

    restored_payload = torch.load(model_path, map_location="cpu", weights_only=True)
    restored = SpaceTimeFNO2d(config)
    restored.load_state_dict(restored_payload["state_dict"])
    restored.eval()
    restored_conditions = (_to_torch(validation_conditions) - restored_payload["condition_mean"]) / restored_payload[
        "condition_scale"
    ]
    with torch.no_grad():
        replay = restored(
            validation_initial_tensor,
            restored_conditions,
            times=times,
            positions=positions,
        ).detach().cpu().numpy()
    replay_difference = float(np.max(np.abs(replay - prediction)))
    metrics["checkpoint_replay_max_abs_difference"] = replay_difference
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
    _write_json(branch_dir / "metrics.json", metrics)
    return metrics


def _fit_baselines(fold: dict[str, Any], data: dict[str, Any], output: Path) -> dict[str, Any]:
    train_rows = fold["training_rows"]
    validation_rows = fold["validation_rows"]
    train_fields = data["fields"][train_rows]
    train_initial = data["initial"][train_rows]
    validation_initial = data["initial"][validation_rows]
    validation_conditions = data["conditions"][validation_rows]
    pod_prediction = _fit_pod_ridge(
        train_fields,
        train_initial,
        data["conditions"][train_rows],
        validation_initial,
        validation_conditions,
    )
    truth = data["fields"][validation_rows]
    groups = data["parameter_groups"][validation_rows]
    case_hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
    persistence = np.repeat(validation_initial[:, :, None, :], truth.shape[2], axis=2)
    fold_dir = output / "baselines" / f"fold_{fold['fold']:02d}"
    fold_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, prediction in (("POD_Ridge", pod_prediction), ("persistence", persistence)):
        np.savez_compressed(
            fold_dir / f"{name}_validation_predictions.npz",
            prediction=prediction,
            truth=truth,
            parameter_group=groups,
            case_sha256=case_hashes,
            stage=data["stages"][validation_rows],
            cycle=data["cycles"][validation_rows],
        )
        metrics = {
            "status": "completed_fno2d_case_group_cv_baseline",
            "model": name,
            "fold": fold["fold"],
            "training_case_hashes": fold["training_case_hashes"],
            "validation_cases": fold["validation_cases"],
            "validation": _score(prediction, truth, groups, case_hashes),
            "fresh_solver_calls": 0,
        }
        _write_json(fold_dir / f"{name}_metrics.json", metrics)
        results[name] = metrics
    return results


def _pooled_score(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    prediction = np.concatenate([row["prediction"] for row in rows], axis=0)
    truth = np.concatenate([row["truth"] for row in rows], axis=0)
    groups = np.concatenate([row["parameter_group"] for row in rows], axis=0)
    hashes = np.concatenate([row["case_sha256"].astype(str) for row in rows], axis=0)
    return _score(prediction, truth, groups, hashes)


def _mean_sd(values: list[float]) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": [float(value) for value in values],
    }


def _build_summary(output: Path, data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    neural_results: dict[str, Any] = {}
    for name in CANDIDATES:
        seed_scores: dict[str, Any] = {}
        seed_parameter_scores: dict[str, Any] = {}
        for seed in SEEDS:
            saved_rows = []
            for fold in folds:
                path = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "validation_predictions.npz"
                with np.load(path, allow_pickle=False) as saved:
                    saved_rows.append({key: saved[key] for key in saved.files})
            pooled = _pooled_score(saved_rows)
            seed_scores[str(seed)] = {key: pooled[key] for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")}
            seed_parameter_scores[str(seed)] = pooled["by_parameter"]
        metric_names = ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
        aggregate = {
            metric: _mean_sd([seed_scores[str(seed)][metric] for seed in SEEDS]) for metric in metric_names
        }
        group_aggregate = {}
        for group in (1, 2):
            group_aggregate[str(group)] = {
                metric: _mean_sd([seed_parameter_scores[str(seed)][str(group)][metric] for seed in SEEDS])
                for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
            }
        neural_results[name] = {
            "trainable_parameters": _parameter_count(_config(name)),
            "seed_pooled_oof_scores": seed_scores,
            "pooled_oof_mean_sd_across_seeds": aggregate,
            "parameter_group_mean_sd_across_seeds": group_aggregate,
        }

    baseline_results = {}
    for name in ("POD_Ridge", "persistence"):
        rows = []
        for fold in folds:
            path = output / "baselines" / f"fold_{fold['fold']:02d}" / f"{name}_validation_predictions.npz"
            with np.load(path, allow_pickle=False) as saved:
                rows.append({key: saved[key] for key in saved.files})
        pooled = _pooled_score(rows)
        baseline_results[name] = {
            "pooled_oof_scores": {key: pooled[key] for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")},
            "parameter_group_scores": pooled["by_parameter"],
        }

    ranking = sorted(
        CANDIDATES,
        key=lambda name: neural_results[name]["pooled_oof_mean_sd_across_seeds"]["field_rmse_K"]["mean"],
    )
    reference = neural_results["reference_spectral"]["pooled_oof_mean_sd_across_seeds"]
    comparisons = {}
    for name in CANDIDATES:
        candidate = neural_results[name]["pooled_oof_mean_sd_across_seeds"]
        comparisons[name] = {
            metric: float(100.0 * (candidate[metric]["mean"] / reference[metric]["mean"] - 1.0))
            for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
        }

    return {
        "status": "completed_fno2d_case_group_capacity_cv",
        "protocol_sha256": _sha256_file(output / "protocol.json"),
        "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "training_case_count": 8,
        "fold_count": len(folds),
        "neural_fit_count": len(CANDIDATES) * len(folds) * len(SEEDS),
        "updates_per_fit": UPDATES,
        "official_test_labels_loaded": False,
        "fresh_solver_calls": 0,
        "models": neural_results,
        "baselines": baseline_results,
        "change_vs_reference_percent": comparisons,
        "internal_neural_ranking_by_pooled_field_rmse": ranking,
        "decision": "No model is promoted by this internal screen. The ranking is exploratory because it uses only eight historical training cases and no independent cohort.",
    }


def _assert_close_report(actual: dict[str, Any], expected: dict[str, Any], path: str) -> None:
    for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K"):
        if key in expected:
            if not math.isclose(float(actual[key]), float(expected[key]), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"replayed metric mismatch at {path}.{key}")
    for group, group_expected in expected.get("by_parameter", {}).items():
        for key, value in group_expected.items():
            if not math.isclose(
                float(actual["by_parameter"][group][key]), float(value), rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError(f"replayed metric mismatch at {path}.by_parameter.{group}.{key}")
    for case_hash, case_expected in expected.get("by_case", {}).items():
        if actual["by_case"].get(case_hash) != case_expected:
            raise ValueError(f"replayed case metric mismatch at {path}.by_case.{case_hash}")


def _verify_existing(output: Path, *, persist: bool) -> dict[str, Any]:
    data = _load_training_only()
    folds = _folds(data)
    protocol_path = output / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["data_contract"]["training_fields_sha256"] != data["training_fields_sha256"]:
        raise ValueError("training field archive changed since the protocol was recorded")
    if protocol["data_contract"]["training_condition_metadata_sha256"] != data["training_metadata_sha256"]:
        raise ValueError("training case metadata changed since the protocol was recorded")
    protocol_sha256 = _sha256_file(protocol_path)
    verified_neural = 0
    max_replay_difference = 0.0
    for name in CANDIDATES:
        config = _config(name)
        times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
        positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
        for fold in folds:
            train_rows = fold["training_rows"]
            validation_rows = fold["validation_rows"]
            condition_mean = data["conditions"][train_rows].mean(axis=0)
            condition_scale = data["conditions"][train_rows].std(axis=0)
            condition_scale = np.where(condition_scale > 0.0, condition_scale, 1.0)
            validation_initial = _to_torch(data["initial"][validation_rows])
            normalized_conditions = _to_torch(
                (data["conditions"][validation_rows] - condition_mean) / condition_scale
            )
            truth = data["fields"][validation_rows]
            groups = data["parameter_groups"][validation_rows]
            case_hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
            for seed in SEEDS:
                branch_dir = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                metrics = json.loads((branch_dir / "metrics.json").read_text(encoding="utf-8"))
                model_path = branch_dir / "model.pt"
                if metrics["protocol_sha256"] != protocol_sha256:
                    raise ValueError(f"protocol hash mismatch for {name}, fold {fold['fold']}, seed {seed}")
                if metrics["checkpoint_sha256"] != _sha256_file(model_path):
                    raise ValueError(f"checkpoint hash mismatch for {name}, fold {fold['fold']}, seed {seed}")
                payload = torch.load(model_path, map_location="cpu", weights_only=True)
                if payload["config"] != asdict(config) or payload["seed"] != seed or payload["fold"] != fold["fold"]:
                    raise ValueError(f"checkpoint metadata mismatch for {name}, fold {fold['fold']}, seed {seed}")
                model = SpaceTimeFNO2d(config)
                model.load_state_dict(payload["state_dict"])
                model.eval()
                stored_conditions = (_to_torch(data["conditions"][validation_rows]) - payload["condition_mean"]) / payload[
                    "condition_scale"
                ]
                with torch.no_grad():
                    replay = model(
                        validation_initial,
                        stored_conditions,
                        times=times,
                        positions=positions,
                    ).cpu().numpy()
                prediction_path = branch_dir / "validation_predictions.npz"
                with np.load(prediction_path, allow_pickle=False) as saved:
                    prediction = saved["prediction"]
                    if not np.array_equal(saved["truth"], truth):
                        raise ValueError("saved validation labels do not match the training-case fold")
                    if not np.array_equal(saved["parameter_group"], groups):
                        raise ValueError("saved Parameter groups do not match the training-case fold")
                    if not np.array_equal(saved["case_sha256"].astype(str), case_hashes):
                        raise ValueError("saved case hashes do not match the training-case fold")
                replay_difference = float(np.max(np.abs(replay - prediction)))
                max_replay_difference = max(max_replay_difference, replay_difference)
                if replay_difference > REPLAY_TOLERANCE:
                    raise ValueError(f"checkpoint replay failed for {name}, fold {fold['fold']}, seed {seed}")
                replay_metrics = _score(replay, truth, groups, case_hashes)
                _assert_close_report(replay_metrics, metrics["validation"], f"{name}/fold{fold['fold']}/seed{seed}")
                verified_neural += 1

    verified_baselines = 0
    for fold in folds:
        train_rows = fold["training_rows"]
        validation_rows = fold["validation_rows"]
        validation_initial = data["initial"][validation_rows]
        truth = data["fields"][validation_rows]
        groups = data["parameter_groups"][validation_rows]
        case_hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
        pod_replay = _fit_pod_ridge(
            data["fields"][train_rows],
            data["initial"][train_rows],
            data["conditions"][train_rows],
            validation_initial,
            data["conditions"][validation_rows],
        )
        persistence = np.repeat(validation_initial[:, :, None, :], truth.shape[2], axis=2)
        for name, replay in (("POD_Ridge", pod_replay), ("persistence", persistence)):
            fold_dir = output / "baselines" / f"fold_{fold['fold']:02d}"
            with np.load(fold_dir / f"{name}_validation_predictions.npz", allow_pickle=False) as saved:
                prediction = saved["prediction"]
                if not np.array_equal(saved["truth"], truth):
                    raise ValueError(f"baseline {name} saved unexpected validation labels")
            difference = float(np.max(np.abs(replay - prediction)))
            max_replay_difference = max(max_replay_difference, difference)
            if difference > REPLAY_TOLERANCE:
                raise ValueError(f"baseline replay failed for {name}, fold {fold['fold']}")
            metrics = json.loads((fold_dir / f"{name}_metrics.json").read_text(encoding="utf-8"))
            _assert_close_report(
                _score(replay, truth, groups, case_hashes),
                metrics["validation"],
                f"{name}/fold{fold['fold']}",
            )
            verified_baselines += 1

    report = {
        "status": "verified_fno2d_case_group_capacity_cv",
        "protocol_sha256": protocol_sha256,
        "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "verified_neural_checkpoints": verified_neural,
        "verified_baseline_fits": verified_baselines,
        "max_replay_difference": max_replay_difference,
        "replay_tolerance": REPLAY_TOLERANCE,
        "official_test_labels_loaded": False,
        "fresh_training_calls_during_verification": 0,
        "fresh_solver_calls": 0,
    }
    if verified_neural != len(CANDIDATES) * len(folds) * len(SEEDS) or verified_baselines != len(folds) * 2:
        raise ValueError("verification did not cover every declared fit")
    if persist:
        _write_json(output / "verification.json", report)
    return report


def _preflight(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"study output already exists; choose a new directory: {output}")
    data = _load_training_only()
    folds = _folds(data)
    protocol = _protocol(data, folds)
    return {
        "status": "passed_fno2d_case_group_capacity_cv_preflight",
        "output": str(output),
        "training_cases": 8,
        "balanced_folds": len(folds),
        "fold_training_rows": 24,
        "fold_validation_rows": 8,
        "candidate_parameter_counts": {
            name: protocol["models"]["neural_candidates"][name]["trainable_parameters"] for name in CANDIDATES
        },
        "neural_fit_count": len(CANDIDATES) * len(folds) * len(SEEDS),
        "updates_per_fit": UPDATES,
        "estimated_cpu_minutes": protocol["training"]["estimated_cpu_minutes"],
        "official_test_labels_loaded": False,
        "fresh_solver_calls": 0,
    }


def run_study(output: Path) -> dict[str, Any]:
    preflight = _preflight(output)
    data = _load_training_only()
    folds = _folds(data)
    output.mkdir(parents=True, exist_ok=False)
    protocol = _protocol(data, folds)
    _write_json(output / "protocol.json", protocol)
    protocol_sha256 = _sha256_file(output / "protocol.json")

    started = time.perf_counter()
    for fold in folds:
        _fit_baselines(fold, data, output)
        for name in CANDIDATES:
            for seed in SEEDS:
                _fit_fno(
                    name=name,
                    seed=seed,
                    fold=fold,
                    data=data,
                    output=output,
                    protocol_sha256=protocol_sha256,
                )
    summary = _build_summary(output, data, folds)
    summary["total_wall_seconds"] = time.perf_counter() - started
    summary["protocol"] = {
        "candidate_parameter_counts": preflight["candidate_parameter_counts"],
        "seeds": list(SEEDS),
        "updates_per_fit": UPDATES,
        "fold_design": "four case-level folds, each balanced across Parameter 1 and Parameter 2",
    }
    verification = _verify_existing(output, persist=True)
    summary["verification"] = {
        "status": verification["status"],
        "verified_neural_checkpoints": verification["verified_neural_checkpoints"],
        "verified_baseline_fits": verification["verified_baseline_fits"],
        "max_replay_difference": verification["max_replay_difference"],
    }
    _write_json(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "total_wall_seconds": summary["total_wall_seconds"],
        "neural_fit_count": summary["neural_fit_count"],
        "verified_neural_checkpoints": verification["verified_neural_checkpoints"],
        "verified_baseline_fits": verification["verified_baseline_fits"],
        "internal_ranking": summary["internal_neural_ranking_by_pooled_field_rmse"],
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
        result = run_study(output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

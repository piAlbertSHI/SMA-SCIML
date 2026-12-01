"""Match FNO2D input scaling to the case-grouped neural-operator screen.

This fixed-budget follow-up reuses only the eight training cases, their four
case-grouped folds, and the existing three-seed budget. It does not load the
official test cohort or call a physical solver. The reference FNO2D architecture
is retained while its entry field is standardized using each fold's training
rows, matching the input and residual-loss contract of the MLP, DeepONet, and
Fourier-feature operator comparison.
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
    _folds,
    _load_training_only,
    _score,
    _sha256_file,
    _write_json,
)


ROOT = Path(__file__).resolve().parents[1]
PARITY_REFERENCE = ROOT / "evidence/local_studies/operator_case_grouped_parity_20261201_r2"
FNO_REFERENCE = ROOT / "evidence/local_studies/fno2d_case_cv_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1"
MODEL_NAME = "reference_spectral_entry_normalized"
TIME_POINTS = 50
SPACE_POINTS = 101
CONFIG = FNO2DConfig(
    width=16,
    modes_time=6,
    modes_space=10,
    layers=3,
    condition_dim=11,
    output_channels=2,
)


def _tensor64(value: np.ndarray | torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float64)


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
    """Use the FNO's gated correction in the same physical residual units as peers."""
    normalized_correction = normalized_prediction - normalized_initial[:, :, None, :]
    return (
        physical_initial[:, :, None, :]
        + normalized_correction.detach().cpu().numpy() * target_scale.reshape(1, 2, 1, 1)
    )


def _reference_state() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    parity_protocol = json.loads((PARITY_REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    parity_summary = json.loads((PARITY_REFERENCE / "summary.json").read_text(encoding="utf-8"))
    parity_verification = json.loads((PARITY_REFERENCE / "verification.json").read_text(encoding="utf-8"))
    fno_protocol = json.loads((FNO_REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    fno_summary = json.loads((FNO_REFERENCE / "summary.json").read_text(encoding="utf-8"))
    fno_verification = json.loads((FNO_REFERENCE / "verification.json").read_text(encoding="utf-8"))
    return (
        {"protocol": parity_protocol, "summary": parity_summary, "verification": parity_verification},
        {"protocol": fno_protocol, "summary": fno_summary, "verification": fno_verification},
        parity_protocol,
        fno_protocol,
    )


def _historical_reference_runtime() -> dict[str, float | int]:
    paths = sorted((FNO_REFERENCE / "neural" / "reference_spectral").glob("fold_*/seed_*/metrics.json"))
    if len(paths) != len(SEEDS) * 4:
        raise ValueError(f"Expected 12 reference FNO2D fits for runtime estimation, found {len(paths)}")
    durations = []
    for path in paths:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics["updates"] != UPDATES:
            raise ValueError(f"Historical FNO2D update budget differs in {path}")
        durations.append(float(metrics["training_seconds"]))
    total = float(sum(durations))
    return {
        "historical_fit_count": len(durations),
        "historical_total_fit_seconds": total,
        "historical_mean_fit_seconds": float(np.mean(durations)),
        "estimated_new_total_fit_seconds": total,
    }


def _preflight(output: Path) -> dict[str, Any]:
    output = Path(output).resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("study output must remain inside the repository workspace") from error
    if output.exists():
        raise FileExistsError(f"Use a new normalized-FNO2D experiment directory: {output}")

    parity, fno, parity_protocol, fno_protocol = _reference_state()
    if parity["verification"].get("status") != "verified_case_grouped_operator_parity":
        raise ValueError("The MLP/DeepONet/Fourier-feature reference is not verified")
    if fno["verification"].get("status") != "verified_fno2d_case_group_capacity_cv":
        raise ValueError("The original FNO2D reference is not verified")
    data = _load_training_only()
    if data["training_fields_sha256"] != parity_protocol["data_contract"]["training_fields_sha256"]:
        raise ValueError("The operator parity and current training-field archive do not match")
    if data["training_fields_sha256"] != fno_protocol["data_contract"]["training_fields_sha256"]:
        raise ValueError("The original FNO2D and current training-field archive do not match")
    if data["training_metadata_sha256"] != parity_protocol["data_contract"]["training_condition_metadata_sha256"]:
        raise ValueError("The operator parity training metadata do not match the current archive")
    if data["training_metadata_sha256"] != fno_protocol["data_contract"]["training_condition_metadata_sha256"]:
        raise ValueError("The original FNO2D training metadata do not match the current archive")
    if parity["verification"].get("official_test_labels_loaded") or fno["verification"].get("official_test_labels_loaded"):
        raise ValueError("A reference unexpectedly records access to official test labels")
    if _sha256_file(PARITY_REFERENCE / "protocol.json") != parity["verification"]["protocol_sha256"]:
        raise ValueError("The operator parity protocol changed after verification")
    if _sha256_file(FNO_REFERENCE / "protocol.json") != fno["verification"]["protocol_sha256"]:
        raise ValueError("The original FNO2D protocol changed after verification")

    runtime = _historical_reference_runtime()
    return {
        "status": "preflight_passed_normalized_fno2d_operator_parity",
        "output": str(output),
        "training_cases": len(data["case_groups"]),
        "training_fields": int(len(data["fields"])),
        "folds": len(_folds(data)),
        "seeds": list(SEEDS),
        "updates_per_fit": UPDATES,
        "fit_count": len(SEEDS) * len(_folds(data)),
        "estimated_training_minutes_from_matched_fno_reference": runtime["estimated_new_total_fit_seconds"] / 60.0,
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
        "reference_operator_verification": parity["verification"]["status"],
        "reference_fno2d_verification": fno["verification"]["status"],
    }


def _protocol(data: dict[str, Any], folds: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    parity, fno, _, _ = _reference_state()
    runtime = _historical_reference_runtime()
    return {
        "status": "prepared_normalized_fno2d_operator_parity",
        "purpose": "Close the fold-local entry-field scaling mismatch in the existing WP4 operator comparison.",
        "data_contract": {
            "training_case_count": len(data["case_groups"]),
            "training_field_count": int(len(data["fields"])),
            "training_fields_sha256": data["training_fields_sha256"],
            "training_condition_metadata_sha256": data["training_metadata_sha256"],
            "official_test_labels_loaded": False,
            "official_test_labels_used_for_selection": False,
            "physical_solver_calls": 0,
        },
        "reference_studies": {
            "operator_parity_path": PARITY_REFERENCE.relative_to(ROOT).as_posix(),
            "operator_parity_protocol_sha256": parity["verification"]["protocol_sha256"],
            "operator_parity_summary_sha256": _sha256_file(PARITY_REFERENCE / "summary.json"),
            "operator_parity_verification_sha256": _sha256_file(PARITY_REFERENCE / "verification.json"),
            "original_fno2d_path": FNO_REFERENCE.relative_to(ROOT).as_posix(),
            "original_fno2d_protocol_sha256": fno["verification"]["protocol_sha256"],
            "original_fno2d_summary_sha256": _sha256_file(FNO_REFERENCE / "summary.json"),
            "original_fno2d_verification_sha256": _sha256_file(FNO_REFERENCE / "verification.json"),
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
            "design": "Exact same four balanced complete-case folds as the verified MLP/DeepONet/Fourier-feature comparison.",
            "training_validation_case_overlap": False,
            "scaler_fit_role": "training cases within each fold only",
            "primary_metric": "pooled out-of-fold full-field RMSE across both channels and all 50x101 grid nodes",
            "entry_contract": "hard-preserved observed field at local time zero",
            "official_test_cohort_replayed": False,
            "promotion_permitted": False,
        },
        "input_and_objective_contract": {
            "conditions": "same 11 controls, fold-standardized with training rows only",
            "entry_field": "fold-standardized per channel using training fields only, matching the other three neural candidates",
            "output": "gated residual over the observed entry field, scaled by the same training-fold per-channel residual RMS",
            "loss": "mean squared normalized residual error, identical algebraic target and gate to the matched neural-operator candidates",
            "change_from_original_fno2d": "only the entry-field representation and its corresponding residual-unit mapping; FNO2D width, modes, layers, folds, seeds and optimizer budget remain fixed",
        },
        "model": {
            "family": "regular-grid space-time Fourier neural operator",
            "configuration": asdict(CONFIG),
            "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
            "input": "11 normalized controls plus the standardized 2x101 entry field on a 50x101 regular time-space grid",
        },
        "training": {
            "seeds": list(SEEDS),
            "updates_per_fit": UPDATES,
            "fit_count": len(SEEDS) * len(folds),
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip_norm": GRADIENT_CLIP,
            "batching": "full-batch training rows within each fold",
            "dtype": "CPU float64",
            "estimated_fit_seconds_from_exact_historical_reference": runtime["estimated_new_total_fit_seconds"],
            "estimate_basis": "The exact reference_spectral configuration completed the same 12 fold-seed fits at the same update count in this workspace.",
        },
        "non_matched_capacity_boundary": "Trainable parameter count and per-update FLOPs remain architecture-dependent; this study standardizes data, loss, fold, seed and update budget but does not claim compute- or capacity-matched architecture ablation.",
        "source_sha256": {
            "runner": _sha256_file(Path(__file__).resolve()),
            "fno2d_model": _sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
            "operator_parity_runner": _sha256_file(ROOT / "examples/operator_case_grouped_parity.py"),
            "operator_parity_protocol": _sha256_file(PARITY_REFERENCE / "protocol.json"),
            "original_fno2d_runner": _sha256_file(ROOT / "examples/fno2d_case_cv.py"),
            "original_fno2d_protocol": _sha256_file(FNO_REFERENCE / "protocol.json"),
            "training_fields_archive": data["training_fields_sha256"],
        },
        "output_path": output.relative_to(ROOT).as_posix(),
        "selection_rule": "Report the normalized FNO2D beside the existing case-grouped models; no internal winner is promoted because no untouched confirmation cohort remains.",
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
    train_conditions = data["conditions"][train_rows]
    validation_conditions = data["conditions"][validation_rows]
    scales = _scalers(
        train_initial,
        validation_initial,
        train_conditions,
        validation_conditions,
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
                raise RuntimeError(f"non-finite loss in fold {fold['fold']}, seed {seed}")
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

    branch_dir = output / "neural" / MODEL_NAME / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
    branch_dir.mkdir(parents=True, exist_ok=False)
    model_path = branch_dir / "model.pt"
    torch.save(
        {
            "schema": "fno2d_normalized_operator_parity_v1",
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
            "schema": "fno2d_normalized_operator_parity_training_state_v1",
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
    replay = _physical_prediction(
        replay_normalized,
        validation_initial_tensor,
        validation_initial,
        target_scale,
    )
    replay_difference = float(np.max(np.abs(replay - prediction)))
    if replay_difference > REPLAY_TOLERANCE:
        raise RuntimeError(f"checkpoint replay failed in fold {fold['fold']}, seed {seed}")

    metrics = {
        "status": "completed_normalized_fno2d_operator_parity_fit",
        "model": MODEL_NAME,
        "fold": fold["fold"],
        "seed": seed,
        "updates": UPDATES,
        "training_seconds": training_seconds,
        "parameter_count": int(model.parameter_report()["trainable"]),
        "training_case_hashes": fold["training_case_hashes"],
        "validation_cases": fold["validation_cases"],
        "validation": _score(prediction, truth, groups, case_hashes),
        "training_loss_first": history[0]["loss"],
        "training_loss_last": history[-1]["loss"],
        "checkpoint_replay_max_abs_difference": replay_difference,
        "checkpoint_sha256": _sha256_file(model_path),
        "protocol_sha256": protocol_sha256,
        "fresh_solver_calls": 0,
    }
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


def _mean_sd(values: list[float]) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": [float(value) for value in values],
    }


def _pooled_score(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    return _score(
        np.concatenate([row["prediction"] for row in rows], axis=0),
        np.concatenate([row["truth"] for row in rows], axis=0),
        np.concatenate([row["parameter_group"] for row in rows], axis=0),
        np.concatenate([row["case_sha256"].astype(str) for row in rows], axis=0),
    )


def _summary(output: Path, data: dict[str, Any], folds: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    seed_scores: dict[str, Any] = {}
    seed_group_scores: dict[str, Any] = {}
    fit_seconds = []
    for fold in folds:
        for seed in SEEDS:
            metrics = json.loads(
                (
                    output
                    / "neural"
                    / MODEL_NAME
                    / f"fold_{fold['fold']:02d}"
                    / f"seed_{seed}"
                    / "metrics.json"
                ).read_text(encoding="utf-8")
            )
            fit_seconds.append(float(metrics["training_seconds"]))
    for seed in SEEDS:
        saved_rows = []
        for fold in folds:
            path = (
                output
                / "neural"
                / MODEL_NAME
                / f"fold_{fold['fold']:02d}"
                / f"seed_{seed}"
                / "validation_predictions.npz"
            )
            with np.load(path, allow_pickle=False) as saved:
                saved_rows.append({key: saved[key] for key in saved.files})
        pooled = _pooled_score(saved_rows)
        seed_scores[str(seed)] = {
            key: pooled[key]
            for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
        }
        seed_group_scores[str(seed)] = pooled["by_parameter"]

    scalar_metrics = ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
    aggregate = {
        metric: _mean_sd([float(seed_scores[str(seed)][metric]) for seed in SEEDS])
        for metric in scalar_metrics
    }
    parameter_aggregate = {
        str(group): {
            metric: _mean_sd(
                [float(seed_group_scores[str(seed)][str(group)][metric]) for seed in SEEDS]
            )
            for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
        }
        for group in (1, 2)
    }

    parity = json.loads((PARITY_REFERENCE / "summary.json").read_text(encoding="utf-8"))
    fno = json.loads((FNO_REFERENCE / "summary.json").read_text(encoding="utf-8"))
    comparison: dict[str, Any] = {
        "FNO2D_entry_normalized": {
            "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
            "pooled_oof_mean_sd_across_seeds": aggregate,
            "parameter_group_mean_sd_across_seeds": parameter_aggregate,
            "preprocessing_and_loss_match": True,
        }
    }
    for name in ("dense_mlp", "fourier_feature_operator", "deeponet"):
        comparison[name] = {
            "trainable_parameters": parity["models"][name]["trainable_parameters"],
            "pooled_oof_mean_sd_across_seeds": parity["models"][name]["pooled_oof_mean_sd_across_seeds"],
            "parameter_group_mean_sd_across_seeds": parity["models"][name]["parameter_group_mean_sd_across_seeds"],
            "preprocessing_and_loss_match": True,
        }
    comparison["FNO2D_original_raw_entry"] = {
        "trainable_parameters": fno["models"]["reference_spectral"]["trainable_parameters"],
        "pooled_oof_mean_sd_across_seeds": fno["models"]["reference_spectral"]["pooled_oof_mean_sd_across_seeds"],
        "parameter_group_mean_sd_across_seeds": fno["models"]["reference_spectral"]["parameter_group_mean_sd_across_seeds"],
        "preprocessing_and_loss_match": False,
        "comparison_role": "within-architecture historical preprocessing reference",
    }
    comparison["POD_Ridge"] = {
        "trainable_parameters": None,
        "pooled_oof_scores": parity["matched_baselines_from_reference_screen"]["POD_Ridge"]["pooled_oof_scores"],
        "parameter_group_scores": parity["matched_baselines_from_reference_screen"]["POD_Ridge"]["parameter_group_scores"],
        "preprocessing_and_loss_match": False,
        "comparison_role": "deterministic non-neural baseline",
    }

    artifacts = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name not in {"summary.json", "verification.json"}:
            artifacts[path.relative_to(output).as_posix()] = _sha256_file(path)
    return {
        "status": "completed_normalized_fno2d_operator_parity",
        "protocol_sha256": _sha256_file(output / "protocol.json"),
        "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "training_case_count": len(data["case_groups"]),
        "fold_count": len(folds),
        "neural_fit_count": len(SEEDS) * len(folds),
        "updates_per_fit": UPDATES,
        "official_test_labels_loaded": False,
        "fresh_solver_calls": 0,
        "total_fit_seconds": float(sum(fit_seconds)),
        "total_wall_seconds": float(wall_seconds),
        "normalized_fno2d": {
            "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
            "seed_pooled_oof_scores": seed_scores,
            "pooled_oof_mean_sd_across_seeds": aggregate,
            "parameter_group_mean_sd_across_seeds": parameter_aggregate,
        },
        "same_fold_comparison": comparison,
        "decision": "Internal matched-input and matched-loss comparison only; no checkpoint is promoted because no untouched confirmation cohort remains.",
        "capacity_boundary": "Parameter counts and per-update compute remain architecture-dependent. This study matches data, folds, input scaling, residual target, hard-entry contract, seeds, optimizer and update count.",
        "artifact_sha256": artifacts,
    }


def verify(output: Path, *, persist: bool = True) -> dict[str, Any]:
    output = Path(output).resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("study output must remain inside the repository workspace") from error
    protocol_path = output / "protocol.json"
    summary_path = output / "summary.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runner_hash_at_audit = _sha256_file(Path(__file__).resolve())
    runner_hash_at_fit = protocol["source_sha256"]["runner"]
    correction_path = output / "verification_correction.json"
    if runner_hash_at_fit != runner_hash_at_audit:
        if not correction_path.is_file():
            raise ValueError("runner source changed after fitting without a post-run audit correction")
        correction = json.loads(correction_path.read_text(encoding="utf-8"))
        if correction.get("training_runner_sha256") != runner_hash_at_fit:
            raise ValueError("post-run correction does not preserve the runner hash recorded at fit time")
        if correction.get("audit_runner_sha256") != runner_hash_at_audit:
            raise ValueError("post-run correction does not match the current audit runner")
        if correction.get("protocol_sha256") != _sha256_file(protocol_path):
            raise ValueError("post-run correction is bound to a different protocol")
        if correction.get("fresh_training_calls") != 0 or correction.get("fresh_solver_calls") != 0:
            raise ValueError("post-run correction must not make training or solver calls")
        correction_runner = ROOT / correction["audit_utility_path"]
        if correction.get("audit_utility_sha256") != _sha256_file(correction_runner):
            raise ValueError("post-run correction utility source hash mismatch")
    source_paths = {
        "fno2d_model": ROOT / "SciML/models/operators/fno2d.py",
        "operator_parity_runner": ROOT / "examples/operator_case_grouped_parity.py",
        "operator_parity_protocol": PARITY_REFERENCE / "protocol.json",
        "original_fno2d_runner": ROOT / "examples/fno2d_case_cv.py",
        "original_fno2d_protocol": FNO_REFERENCE / "protocol.json",
        "training_fields_archive": ROOT / "data/historical12_training_fields.npz",
    }
    for name, path in source_paths.items():
        if protocol["source_sha256"].get(name) != _sha256_file(path):
            raise ValueError(f"source hash mismatch for {name}")
    data = _load_training_only()
    folds = _folds(data)
    if protocol["data_contract"]["training_fields_sha256"] != data["training_fields_sha256"]:
        raise ValueError("training field archive changed since the protocol was recorded")
    if protocol["data_contract"]["training_condition_metadata_sha256"] != data["training_metadata_sha256"]:
        raise ValueError("training metadata changed since the protocol was recorded")
    if protocol["reference_studies"]["operator_parity_protocol_sha256"] != _sha256_file(
        PARITY_REFERENCE / "protocol.json"
    ):
        raise ValueError("the matched operator comparison protocol changed")
    if protocol["reference_studies"]["original_fno2d_protocol_sha256"] != _sha256_file(
        FNO_REFERENCE / "protocol.json"
    ):
        raise ValueError("the historical FNO2D reference protocol changed")
    reference_hash_checks = (
        ("operator_parity_summary_sha256", PARITY_REFERENCE / "summary.json"),
        ("operator_parity_verification_sha256", PARITY_REFERENCE / "verification.json"),
        ("original_fno2d_summary_sha256", FNO_REFERENCE / "summary.json"),
        ("original_fno2d_verification_sha256", FNO_REFERENCE / "verification.json"),
    )
    for key, path in reference_hash_checks:
        if protocol["reference_studies"].get(key) != _sha256_file(path):
            raise ValueError(f"reference evidence hash mismatch for {key}")
    parity_verification = json.loads((PARITY_REFERENCE / "verification.json").read_text(encoding="utf-8"))
    fno_verification = json.loads((FNO_REFERENCE / "verification.json").read_text(encoding="utf-8"))
    if parity_verification.get("status") != "verified_case_grouped_operator_parity":
        raise ValueError("the matched operator reference is not currently verified")
    if fno_verification.get("status") != "verified_fno2d_case_group_capacity_cv":
        raise ValueError("the historical FNO2D reference is not currently verified")
    if parity_verification.get("official_test_labels_loaded") or fno_verification.get("official_test_labels_loaded"):
        raise ValueError("a reference study records official test-label access")
    expected_fold_assignment = [
        {
            "fold": fold["fold"],
            "training_case_hashes": fold["training_case_hashes"],
            "validation_cases": fold["validation_cases"],
        }
        for fold in folds
    ]
    if protocol.get("fold_assignment") != expected_fold_assignment:
        raise ValueError("registered fold assignment does not match the current training archive")
    if protocol["training"].get("seeds") != list(SEEDS) or protocol["training"].get("updates_per_fit") != UPDATES:
        raise ValueError("registered seed or update budget changed")
    protocol_sha256 = _sha256_file(protocol_path)
    times = torch.linspace(0.0, 1.0, TIME_POINTS, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, SPACE_POINTS, dtype=torch.float64)
    checkpoint_count = 0
    max_replay_difference = 0.0
    replay_rows: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    with threadpool_limits(limits=1):
        for fold in folds:
            train_rows = fold["training_rows"]
            validation_rows = fold["validation_rows"]
            for seed in SEEDS:
                branch_dir = output / "neural" / MODEL_NAME / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                metrics = json.loads((branch_dir / "metrics.json").read_text(encoding="utf-8"))
                payload = torch.load(branch_dir / "model.pt", map_location="cpu", weights_only=True)
                if metrics["protocol_sha256"] != protocol_sha256:
                    raise ValueError(f"protocol hash mismatch for fold {fold['fold']}, seed {seed}")
                if metrics["checkpoint_sha256"] != _sha256_file(branch_dir / "model.pt"):
                    raise ValueError(f"checkpoint hash mismatch for fold {fold['fold']}, seed {seed}")
                if payload["config"] != asdict(CONFIG) or payload["seed"] != seed or payload["fold"] != fold["fold"]:
                    raise ValueError(f"checkpoint metadata mismatch for fold {fold['fold']}, seed {seed}")
                if payload["updates"] != UPDATES or metrics["updates"] != UPDATES:
                    raise ValueError(f"update count mismatch for fold {fold['fold']}, seed {seed}")
                if payload.get("training_case_hashes") != fold["training_case_hashes"]:
                    raise ValueError(f"training-case manifest mismatch for fold {fold['fold']}, seed {seed}")
                if metrics.get("training_case_hashes") != fold["training_case_hashes"]:
                    raise ValueError(f"metrics training-case manifest mismatch for fold {fold['fold']}, seed {seed}")
                expected_scales = _scalers(
                    data["initial"][train_rows],
                    data["initial"][validation_rows],
                    data["conditions"][train_rows],
                    data["conditions"][validation_rows],
                    data["fields"][train_rows],
                )
                for field, expected in (
                    ("condition_mean", expected_scales["condition_mean"]),
                    ("condition_scale", expected_scales["condition_scale"]),
                    ("entry_mean", expected_scales["entry_mean"]),
                    ("entry_scale", expected_scales["entry_scale"]),
                    ("target_scale", expected_scales["target_scale"]),
                ):
                    if not np.array_equal(payload[field].detach().cpu().numpy(), expected):
                        raise ValueError(f"training-fold scale mismatch for {field}, fold {fold['fold']}")
                history = json.loads((branch_dir / "training_history.json").read_text(encoding="utf-8"))
                if len(history) != UPDATES:
                    raise ValueError(f"training history length mismatch for fold {fold['fold']}, seed {seed}")
                if [int(row["update"]) for row in history] != list(range(1, UPDATES + 1)):
                    raise ValueError(f"training update sequence mismatch for fold {fold['fold']}, seed {seed}")
                if not all(math.isfinite(float(row["loss"])) for row in history):
                    raise ValueError(f"non-finite loss found in fold {fold['fold']}, seed {seed}")
                training_state = torch.load(
                    branch_dir / "training_state.pt", map_location="cpu", weights_only=True
                )
                if training_state.get("updates_completed") != UPDATES:
                    raise ValueError(f"optimizer-state update count mismatch for fold {fold['fold']}, seed {seed}")
                if "optimizer_state_dict" not in training_state or "torch_rng_state" not in training_state:
                    raise ValueError(f"optimizer or RNG state is absent for fold {fold['fold']}, seed {seed}")

                model = SpaceTimeFNO2d(CONFIG)
                model.load_state_dict(payload["state_dict"])
                model.eval()
                raw_validation_initial = data["initial"][validation_rows]
                normalized_initial = (
                    _tensor64(raw_validation_initial) - payload["entry_mean"]
                ) / payload["entry_scale"]
                normalized_conditions = (
                    _tensor64(data["conditions"][validation_rows]) - payload["condition_mean"]
                ) / payload["condition_scale"]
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
                    raw_validation_initial,
                    payload["target_scale"].detach().cpu().numpy(),
                )
                stored = np.load(branch_dir / "validation_predictions.npz", allow_pickle=False)
                try:
                    saved_prediction = stored["prediction"]
                    row = {key: stored[key] for key in stored.files}
                finally:
                    stored.close()
                difference = float(np.max(np.abs(prediction - saved_prediction)))
                max_replay_difference = max(max_replay_difference, difference)
                if difference > REPLAY_TOLERANCE:
                    raise ValueError(f"checkpoint replay mismatch for fold {fold['fold']}, seed {seed}")
                actual_score = _score(
                    prediction,
                    data["fields"][validation_rows],
                    data["parameter_groups"][validation_rows],
                    np.asarray(data["case_hashes"], dtype="U64")[validation_rows],
                )
                if actual_score != metrics["validation"]:
                    raise ValueError(f"validation metric mismatch for fold {fold['fold']}, seed {seed}")
                if np.max(np.abs(prediction[:, :, 0, :] - raw_validation_initial)) != 0.0:
                    raise ValueError(f"hard entry-field gate failed for fold {fold['fold']}, seed {seed}")
                replay_rows[(fold["fold"], seed)] = row
                checkpoint_count += 1

    expected_summary = _summary(output, data, folds, float(summary["total_wall_seconds"]))
    actual_summary = {key: value for key, value in summary.items() if key not in {"preflight", "verification"}}
    if expected_summary != actual_summary:
        raise ValueError("summary metrics, comparison, timing or artifact inventory do not replay")
    for relative, expected_hash in summary["artifact_sha256"].items():
        if _sha256_file(output / relative) != expected_hash:
            raise ValueError(f"artifact hash mismatch: {relative}")
    verification = {
        "status": "verified_normalized_fno2d_operator_parity",
        "protocol_sha256": protocol_sha256,
        "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "verified_neural_checkpoints": checkpoint_count,
        "max_replay_difference": max_replay_difference,
        "replay_tolerance": REPLAY_TOLERANCE,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
        "hard_entry_gate_max_error_K": 0.0,
        "pooled_oof_metrics_recomputed": True,
        "all_artifact_hashes_match": True,
    }
    if persist:
        _write_json(output / "verification.json", verification)
    return verification


def _summary_from_rows(output: Path, data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    seed_scores = {}
    seed_group_scores = {}
    for seed in SEEDS:
        rows = []
        for fold in folds:
            path = output / "neural" / MODEL_NAME / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "validation_predictions.npz"
            with np.load(path, allow_pickle=False) as saved:
                rows.append({key: saved[key] for key in saved.files})
        pooled = _pooled_score(rows)
        seed_scores[str(seed)] = {
            key: pooled[key]
            for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
        }
        seed_group_scores[str(seed)] = pooled["by_parameter"]
    aggregate = {
        metric: _mean_sd([float(seed_scores[str(seed)][metric]) for seed in SEEDS])
        for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
    }
    parameter_aggregate = {
        str(group): {
            metric: _mean_sd(
                [float(seed_group_scores[str(seed)][str(group)][metric]) for seed in SEEDS]
            )
            for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
        }
        for group in (1, 2)
    }
    return {
        "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
        "seed_pooled_oof_scores": seed_scores,
        "pooled_oof_mean_sd_across_seeds": aggregate,
        "parameter_group_mean_sd_across_seeds": parameter_aggregate,
    }


def run(output: Path) -> dict[str, Any]:
    preflight = _preflight(output)
    data = _load_training_only()
    folds = _folds(data)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "protocol.json", _protocol(data, folds, output))
    protocol_sha256 = _sha256_file(output / "protocol.json")
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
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
    summary = _summary(output, data, folds, wall_seconds)
    summary["preflight"] = preflight
    _write_json(output / "summary.json", summary)
    verification = verify(output, persist=True)
    summary["verification"] = verification
    _write_json(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "output": str(output),
        "total_wall_seconds": wall_seconds,
        "total_fit_seconds": summary["total_fit_seconds"],
        "neural_fit_count": summary["neural_fit_count"],
        "verified_neural_checkpoints": verification["verified_neural_checkpoints"],
        "max_replay_difference": verification["max_replay_difference"],
        "full_field_rmse_mean_K": summary["normalized_fno2d"]["pooled_oof_mean_sd_across_seeds"]["field_rmse_K"]["mean"],
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.preflight and args.verify_only:
        parser.error("--preflight and --verify-only cannot be used together")
    result = verify(args.output, persist=False) if args.verify_only else _preflight(args.output) if args.preflight else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

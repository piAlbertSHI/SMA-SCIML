"""Compare four WP4 field models using only the frozen 37-case training role.

The 13-case calibration and 13-case test partitions are never read from HDF5.
All learned preprocessing and POD bases are fitted inside six stratified,
condition-grouped folds of the original training partition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from SciML.models.v11.spatiotemporal_operator import SIDE_INPUT_KEYS
from examples.fno2d_case_cv import _sha256_file, _write_json
from examples.operator_case_grouped_parity import (
    MODEL_CONFIGS,
    REPLAY_TOLERANCE,
    SEEDS,
    UPDATES,
    _coordinates,
    _inputs,
    _make_model,
    _parameter_count,
    _prediction,
    _score,
    _torch64,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT.parents[1] / "gx101r1/SciML/datasets/v12-learning-existing63-20260910"
SPLIT_PROTOCOL = ROOT / "evidence/local_studies/wp2_wp4_existing_replay_20261127_r2/protocol.json"
REFERENCE_RUN = ROOT / "evidence/local_studies/operator_case_grouped_parity_20261201_r2"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_training_cohort_case_cv_20261202_r1"
FOLD_COUNT = 6
FOLD_SEED = 20261202
POD_RANK = 16
POD_ALPHA = 1.0
CONTEXT_WIDTH = len(SIDE_INPUT_KEYS) + 2 + 2 + 6
FIELD_SHAPE = (2, 50, 101)

CASE_COLUMNS = (
    "case_id",
    "condition_id",
    "material_id",
    "physics_ok",
    "observation_contract_ok",
    "paper_grade_valid",
    "radius_m",
    "thickness_m",
    "pressure_Pa",
    "flush_volume_target_ratio",
    "exchange_duration_s",
    "cycle_count",
    "hdf5_group",
)
CYCLE_COLUMNS = (
    "case_id",
    "condition_id",
    "cycle_index",
    "hdf5_cycle_group",
    "physics_ok",
    "cycle_fields_finite",
    "artifact_complete",
)
PARAMETER_CODE = {"recA": 1, "recAs": 2}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _case_hash(condition_id: str) -> str:
    return _sha256_bytes(condition_id.encode("utf-8"))


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def _load_training_only() -> dict[str, Any]:
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"existing dataset is unavailable: {DATASET_ROOT}")
    if not SPLIT_PROTOCOL.is_file():
        raise FileNotFoundError(f"frozen role manifest is unavailable: {SPLIT_PROTOCOL}")

    split_protocol = json.loads(SPLIT_PROTOCOL.read_text(encoding="utf-8"))
    split = split_protocol["condition_splits"]
    train_conditions = set(map(str, split["train"]))
    calibration_conditions = set(map(str, split["calibration"]))
    test_conditions = set(map(str, split["test"]))
    if (len(train_conditions), len(calibration_conditions), len(test_conditions)) != (37, 13, 13):
        raise ValueError("the frozen 37/13/13 condition roles have changed")
    if train_conditions & calibration_conditions or train_conditions & test_conditions or calibration_conditions & test_conditions:
        raise ValueError("the frozen condition roles overlap")
    if len(train_conditions | calibration_conditions | test_conditions) != 63:
        raise ValueError("the frozen condition roles do not cover the 63-case cohort")

    quality = json.loads((DATASET_ROOT / "quality_report.json").read_text(encoding="utf-8"))
    provenance = json.loads((DATASET_ROOT / "provenance.json").read_text(encoding="utf-8"))
    expected_content_hash = split_protocol["dataset_source_content_sha256"]
    if quality.get("source_content_sha256") != expected_content_hash:
        raise ValueError("the local dataset source-content hash differs from the frozen split")
    if int(quality.get("case_count", -1)) != 63 or int(provenance.get("source_artifact_count", -1)) != 63:
        raise ValueError("the local dataset does not match the registered 63-case corpus")

    cases = pd.read_csv(DATASET_ROOT / "case_index.csv", usecols=list(CASE_COLUMNS))
    cycles = pd.read_csv(DATASET_ROOT / "cycle_index.csv", usecols=list(CYCLE_COLUMNS))
    if cases["condition_id"].astype(str).duplicated().any():
        raise ValueError("the dataset maps more than one case to a physical condition")
    if set(cases["condition_id"].astype(str)) != train_conditions | calibration_conditions | test_conditions:
        raise ValueError("the local case index differs from the frozen role manifest")

    # Filter metadata before opening HDF5. Calibration and test field targets are
    # never accessed by this runner.
    train_cases = cases[cases["condition_id"].astype(str).isin(train_conditions)].copy()
    if len(train_cases) != 37:
        raise ValueError(f"expected 37 training-role cases, found {len(train_cases)}")
    if not train_cases["physics_ok"].map(_as_bool).all():
        raise ValueError("a training-role case is not marked physics-valid")
    if not train_cases["observation_contract_ok"].map(_as_bool).all():
        raise ValueError("a training-role case fails the observation contract")
    if not train_cases["paper_grade_valid"].map(_as_bool).all():
        raise ValueError("a training-role case is not marked valid in the source quality audit")
    if not np.all(train_cases["cycle_count"].to_numpy(dtype=int) == 1):
        raise ValueError("the training-role field corpus is expected to contain one cycle per case")
    if not set(train_cases["material_id"].astype(str)).issubset(PARAMETER_CODE):
        raise ValueError("an unregistered material parameter group is present")

    train_case_ids = set(train_cases["case_id"].astype(str))
    train_cycles = cycles[
        cycles["condition_id"].astype(str).isin(train_conditions)
        & cycles["case_id"].astype(str).isin(train_case_ids)
        & (cycles["cycle_index"].astype(int) == 1)
    ].copy()
    if len(train_cycles) != 37 or train_cycles["condition_id"].astype(str).duplicated().any():
        raise ValueError("each training condition must have exactly one cycle-1 field record")
    for column in ("physics_ok", "cycle_fields_finite", "artifact_complete"):
        if not train_cycles[column].map(_as_bool).all():
            raise ValueError(f"a training cycle fails source field-quality flag {column}")

    case_by_id = {
        str(row.case_id): row for row in train_cases.itertuples(index=False)
    }
    samples: list[dict[str, Any]] = []
    with h5py.File(DATASET_ROOT / "fields.h5", "r") as archive:
        for row in train_cycles.sort_values("condition_id").itertuples(index=False):
            case = case_by_id[str(row.case_id)]
            group_code = PARAMETER_CODE[str(case.material_id)]
            cycle = archive[str(row.hdf5_cycle_group)]
            for stage_index, stage_name in (
                (2, "stage2_hold_exchange"),
                (4, "stage4_cooldown_exchange"),
            ):
                stage = cycle[stage_name]
                sma = np.asarray(stage["sma_strip_T_K_t"], dtype=np.float64)
                htf = np.asarray(stage["htf_internal_T_K_t"], dtype=np.float64)
                if sma.shape != (50, 101) or htf.shape != (50, 101):
                    raise ValueError(f"unexpected training field shape in {row.hdf5_cycle_group}/{stage_name}")
                if not np.isfinite(sma).all() or not np.isfinite(htf).all():
                    raise ValueError(f"non-finite training field in {row.hdf5_cycle_group}/{stage_name}")
                stage_code = np.eye(2, dtype=np.float64)[0 if stage_index == 2 else 1]
                parameter_code = np.eye(2, dtype=np.float64)[group_code - 1]
                controls = np.asarray(
                    [
                        float(case.radius_m),
                        float(case.thickness_m),
                        float(case.pressure_Pa),
                        float(case.flush_volume_target_ratio),
                        float(case.exchange_duration_s),
                        float(row.cycle_index),
                    ],
                    dtype=np.float64,
                )
                side = np.asarray(
                    [float(np.asarray(stage["side_state"][key])) for key in SIDE_INPUT_KEYS],
                    dtype=np.float64,
                )
                side = np.where(np.isfinite(side), side, 293.0)
                samples.append(
                    {
                        "case_id": str(case.case_id),
                        "condition_id": str(row.condition_id),
                        "case_sha256": _case_hash(str(row.condition_id)),
                        "parameter_group": group_code,
                        "stage": stage_index,
                        "initial": np.stack((sma[0], htf[0])),
                        "fields": np.stack((sma, htf)),
                        "conditions": np.concatenate((stage_code, parameter_code, controls, side)),
                    }
                )

    if len(samples) != 74 or {sample["stage"] for sample in samples} != {2, 4}:
        raise ValueError("training-only field extraction must produce 74 records across stages 2 and 4")
    groups_by_case: dict[str, int] = {}
    hashes_by_case: dict[str, str] = {}
    for sample in samples:
        case_id = sample["case_id"]
        group = int(sample["parameter_group"])
        case_hash = str(sample["case_sha256"])
        if case_id in groups_by_case and groups_by_case[case_id] != group:
            raise ValueError("one training case is assigned to multiple parameter groups")
        groups_by_case[case_id] = group
        hashes_by_case[case_id] = case_hash
    counts = {group: sum(value == group for value in groups_by_case.values()) for group in (1, 2)}
    if counts != {1: 31, 2: 6} or len(groups_by_case) != 37:
        raise ValueError(f"unexpected training-role Parameter 1/2 counts: {counts}")

    fields = np.stack([sample["fields"] for sample in samples])
    return {
        "fields": fields,
        "initial": fields[:, :, 0, :],
        "conditions": np.stack([sample["conditions"] for sample in samples]),
        "parameter_groups": np.asarray([sample["parameter_group"] for sample in samples], dtype=np.int64),
        "case_ids": np.asarray([sample["case_id"] for sample in samples], dtype="U128"),
        "case_hashes": np.asarray([sample["case_sha256"] for sample in samples], dtype="U64"),
        "stages": np.asarray([sample["stage"] for sample in samples], dtype=np.int64),
        "case_groups": groups_by_case,
        "case_hash_by_id": hashes_by_case,
        "training_case_count": len(groups_by_case),
        "training_field_count": len(samples),
        "role_counts": {"train": 37, "calibration": 13, "test": 13},
        "calibration_test_fields_read": False,
        "solver_calls": 0,
        "dataset_source_content_sha256": expected_content_hash,
        "dataset_file_sha256": {
            name: _sha256_file(DATASET_ROOT / name)
            for name in ("fields.h5", "case_index.csv", "cycle_index.csv", "provenance.json", "quality_report.json")
        },
        "split_protocol_sha256": _sha256_file(SPLIT_PROTOCOL),
        "source_train_condition_count": len(train_conditions),
    }


def _folds(data: dict[str, Any]) -> list[dict[str, Any]]:
    unique_cases = sorted(data["case_groups"], key=lambda case: data["case_hash_by_id"][case])
    labels = np.asarray([data["case_groups"][case] for case in unique_cases], dtype=np.int64)
    splitter = StratifiedKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=FOLD_SEED)
    result = []
    for fold_index, (training_cases, validation_cases) in enumerate(splitter.split(np.zeros(len(unique_cases)), labels), start=1):
        train_case_ids = {unique_cases[index] for index in training_cases}
        validation_case_ids = {unique_cases[index] for index in validation_cases}
        if train_case_ids & validation_case_ids:
            raise ValueError("case-grouped train/validation fold overlap")
        training_rows = np.flatnonzero(np.isin(data["case_ids"], list(train_case_ids)))
        validation_rows = np.flatnonzero(np.isin(data["case_ids"], list(validation_case_ids)))
        validation_groups = {data["case_groups"][case] for case in validation_case_ids}
        validation_group_counts = {
            str(group): sum(data["case_groups"][case] == group for case in validation_case_ids)
            for group in (1, 2)
        }
        if validation_group_counts["2"] != 1 or validation_group_counts["1"] not in (5, 6):
            raise ValueError(f"fold {fold_index} does not hold out five/six Parameter 1 and one Parameter 2 cases")
        if len(training_rows) + len(validation_rows) != data["training_field_count"]:
            raise ValueError("fold row counts do not cover the training-role records exactly")
        if set(data["case_ids"][training_rows]) & set(data["case_ids"][validation_rows]):
            raise ValueError("field-level rows from one physical condition cross a fold boundary")
        result.append(
            {
                "fold": fold_index,
                "training_rows": training_rows,
                "validation_rows": validation_rows,
                "training_case_hashes": sorted(data["case_hash_by_id"][case] for case in train_case_ids),
                "validation_cases": sorted(
                    [
                        {"parameter_group": data["case_groups"][case], "case_sha256": data["case_hash_by_id"][case]}
                        for case in validation_case_ids
                    ],
                    key=lambda entry: entry["case_sha256"],
                ),
                "training_case_count": len(train_case_ids),
                "validation_case_count": len(validation_case_ids),
                "validation_parameter_group_counts": validation_group_counts,
            }
        )
    validation_hashes = [entry["case_sha256"] for fold in result for entry in fold["validation_cases"]]
    if len(validation_hashes) != 37 or len(set(validation_hashes)) != 37:
        raise ValueError("six folds must produce one OOF prediction for each training-role case")
    return result


def _protocol(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    model_parameters = {
        name: _parameter_count(_make_model(name, data["conditions"].shape[1] + 2 * 101))
        for name in MODEL_CONFIGS
    }
    fold_view = [
        {
            key: fold[key]
            for key in (
                "fold",
                "training_case_hashes",
                "validation_cases",
                "training_case_count",
                "validation_case_count",
                "validation_parameter_group_counts",
            )
        }
        for fold in folds
    ]
    return {
        "status": "prepared_training_role_operator_case_cv",
        "purpose": "Matched WP4 field-operator screen using the frozen training role only; calibration and test fields remain sealed.",
        "data_contract": {
            "dataset_source_content_sha256": data["dataset_source_content_sha256"],
            "dataset_file_sha256": data["dataset_file_sha256"],
            "split_protocol_sha256": data["split_protocol_sha256"],
            "original_role_counts": data["role_counts"],
            "training_cases": data["training_case_count"],
            "training_field_records": data["training_field_count"],
            "training_parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
            "calibration_and_test_fields_read": False,
            "solver_calls": 0,
            "field_shape_per_record": list(FIELD_SHAPE),
        },
        "evaluation": {
            "design": "Six-fold stratified case-level OOF within the original 37-case training role; every condition is held out once.",
            "fold_seed": FOLD_SEED,
            "fold_count": FOLD_COUNT,
            "training_validation_case_overlap": False,
            "calibration_role_used": False,
            "test_role_used": False,
            "preprocessing_fit_role": "training cases within each fold only",
            "primary_metric": "pooled out-of-fold RMSE across both fields, both exchange stages and all 50 x 101 grid nodes",
            "entry_contract": "observed entry profile is an input; all predictions preserve the entry profile exactly",
            "reporting_groups": ["Parameter 1", "Parameter 2"],
            "promotion_permitted": False,
        },
        "models": {
            "POD_Ridge": {
                "family": "training-fold proper-orthogonal-decomposition basis with Ridge coefficient regression",
                "rank": POD_RANK,
                "ridge_alpha": POD_ALPHA,
                "trainable_parameters": None,
                "input": "fold-standardized stage/material/geometry/operating/side-state controls and both observed entry profiles",
            },
            **{
                name: {
                    **config,
                    "family": config["family"],
                    "parameters_per_fit": model_parameters[name],
                    "input": "fold-standardized stage/material/geometry/operating/side-state controls and both observed entry profiles",
                    "target": "two-channel residual temperature field with a shared exact-entry time gate",
                }
                for name, config in MODEL_CONFIGS.items()
            },
        },
        "training": {
            "neural_seeds": list(SEEDS),
            "updates_per_fit": UPDATES,
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "weight_decay": 1e-5,
            "gradient_clip_norm": 1.0,
            "batching": "full batch within each fold",
            "dtype": "CPU float64",
            "target_scale": "per-field residual RMS fitted on fold training rows only",
        },
        "fold_assignment": fold_view,
        "source_sha256": {
            "runner": _sha256_file(Path(__file__).resolve()),
            "shared_operator_architectures": _sha256_file(ROOT / "examples/operator_case_grouped_parity.py"),
            "shared_operator_data_contract": _sha256_file(ROOT / "SciML/models/v11/spatiotemporal_operator.py"),
            "frozen_split_protocol": data["split_protocol_sha256"],
        },
        "selection_rule": "Retain all results; OOF architecture ranking is an internal screen and does not change a default model or support external generalization claims.",
    }


def _score_full(
    prediction: np.ndarray,
    truth: np.ndarray,
    parameter_groups: np.ndarray,
    case_hashes: np.ndarray,
    stages: np.ndarray,
) -> dict[str, Any]:
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    groups = np.asarray(parameter_groups, dtype=np.int64)
    hashes = np.asarray(case_hashes).astype(str)
    stages = np.asarray(stages, dtype=np.int64)
    result = _score(prediction, truth, groups, hashes)
    result["by_stage"] = {}
    for stage in (2, 4):
        mask = stages == stage
        result["by_stage"][str(stage)] = {
            "field_rmse_K": _rmse(prediction[mask], truth[mask]),
            "sma_rmse_K": _rmse(prediction[mask, 0], truth[mask, 0]),
            "htf_rmse_K": _rmse(prediction[mask, 1], truth[mask, 1]),
            "case_count": int(len(set(hashes[mask]))),
        }
    result["by_parameter"] = {
        str(group): {
            **result["by_parameter"][str(group)],
            "case_count": int(len(set(hashes[groups == group]))),
        }
        for group in (1, 2)
    }
    for case_hash, values in result["by_case"].items():
        values["record_count"] = int(np.sum(hashes == case_hash))
    return result


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)))))


def _fit_pod_ridge(
    *, fold: dict[str, Any], data: dict[str, Any], output: Path, protocol_sha256: str
) -> dict[str, Any]:
    train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
    train_initial = data["initial"][train_rows]
    validation_initial = data["initial"][validation_rows]
    train_input, validation_input, _ = _inputs(
        train_initial,
        validation_initial,
        data["conditions"][train_rows],
        data["conditions"][validation_rows],
    )
    train_fields = data["fields"][train_rows]
    residual = (train_fields - train_initial[:, :, None, :]).reshape(len(train_fields), -1)
    residual_mean = residual.mean(axis=0)
    centered = residual - residual_mean
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    rank = min(POD_RANK, len(train_fields) - 1, vh.shape[0])
    basis = vh[:rank]
    coefficients = centered @ basis.T
    input_scaler = StandardScaler().fit(train_input)
    coefficient_scaler = StandardScaler().fit(coefficients)
    regressor = Ridge(alpha=POD_ALPHA).fit(
        input_scaler.transform(train_input), coefficient_scaler.transform(coefficients)
    )
    parameter_path = output / "pod_ridge" / f"fold_{fold['fold']:02d}" / "parameters.npz"
    parameter_path.parent.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        parameter_path,
        residual_mean=residual_mean,
        basis=basis,
        input_mean=input_scaler.mean_,
        input_scale=input_scaler.scale_,
        coefficient_mean=coefficient_scaler.mean_,
        coefficient_scale=coefficient_scaler.scale_,
        ridge_coef=regressor.coef_,
        ridge_intercept=regressor.intercept_,
    )
    prediction = _predict_pod_ridge(
        validation_input,
        validation_initial,
        {
            "residual_mean": residual_mean,
            "basis": basis,
            "input_mean": input_scaler.mean_,
            "input_scale": input_scaler.scale_,
            "coefficient_mean": coefficient_scaler.mean_,
            "coefficient_scale": coefficient_scaler.scale_,
            "ridge_coef": regressor.coef_,
            "ridge_intercept": regressor.intercept_,
        },
    )
    truth = data["fields"][validation_rows]
    groups = data["parameter_groups"][validation_rows]
    hashes = data["case_hashes"][validation_rows]
    stages = data["stages"][validation_rows]
    prediction_path = parameter_path.parent / "validation_predictions.npz"
    np.savez_compressed(
        prediction_path,
        prediction=prediction,
        truth=truth,
        parameter_group=groups,
        case_sha256=hashes,
        stage=stages,
    )
    metrics = {
        "status": "completed_training_role_pod_ridge_fold",
        "model": "POD_Ridge",
        "fold": fold["fold"],
        "rank": rank,
        "ridge_alpha": POD_ALPHA,
        "training_case_hashes": fold["training_case_hashes"],
        "validation_cases": fold["validation_cases"],
        "validation": _score_full(prediction, truth, groups, hashes, stages),
        "parameters_sha256": _sha256_file(parameter_path),
        "protocol_sha256": protocol_sha256,
        "fresh_solver_calls": 0,
    }
    _write_json(parameter_path.parent / "metrics.json", metrics)
    return metrics


def _predict_pod_ridge(inputs: np.ndarray, initial: np.ndarray, parameters: dict[str, np.ndarray]) -> np.ndarray:
    scaled_input = (inputs - parameters["input_mean"]) / parameters["input_scale"]
    scaled_coefficients = scaled_input @ parameters["ridge_coef"].T + parameters["ridge_intercept"]
    coefficients = scaled_coefficients * parameters["coefficient_scale"] + parameters["coefficient_mean"]
    residual = parameters["residual_mean"] + coefficients @ parameters["basis"]
    residual = residual.reshape(len(initial), *FIELD_SHAPE)
    times = np.linspace(0.0, 1.0, FIELD_SHAPE[1], dtype=np.float64)
    gate = -np.expm1(-4.0 * times)
    return initial[:, :, None, :] + gate[None, None, :, None] * residual


def _fit_neural_one(
    *, name: str, seed: int, fold: dict[str, Any], data: dict[str, Any], output: Path, protocol_sha256: str
) -> dict[str, Any]:
    train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
    train_fields = data["fields"][train_rows]
    train_initial = data["initial"][train_rows]
    validation_initial = data["initial"][validation_rows]
    train_input, validation_input, scaler = _inputs(
        train_initial,
        validation_initial,
        data["conditions"][train_rows],
        data["conditions"][validation_rows],
    )
    target_scale = np.sqrt(
        np.mean(np.square(train_fields - train_initial[:, :, None, :]), axis=(0, 2, 3))
    ).clip(min=0.1)
    target = _torch64((train_fields - train_initial[:, :, None, :]) / target_scale.reshape(1, 2, 1, 1))
    times = torch.linspace(0.0, 1.0, FIELD_SHAPE[1], dtype=torch.float64)
    gate = -torch.expm1(-4.0 * times).reshape(1, 1, FIELD_SHAPE[1], 1)
    train_tensor = _torch64(train_input)
    validation_tensor = _torch64(validation_input)
    trunk = _coordinates(fourier=name == "fourier_feature_operator")
    torch.manual_seed(seed)
    model = _make_model(name, train_input.shape[1])
    parameter_count = _parameter_count(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    history = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.train()
        for update in range(UPDATES):
            optimizer.zero_grad(set_to_none=True)
            residual_normalized = model(train_tensor, trunk)
            loss = torch.mean((gate * residual_normalized - target) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss for {name}, fold {fold['fold']}, seed {seed}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            history.append({"update": update + 1, "loss": float(loss.detach()), "gradient_norm": float(gradient_norm)})
    training_seconds = time.perf_counter() - started
    prediction = _prediction(model, validation_tensor, validation_initial, target_scale, trunk)
    branch_dir = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
    branch_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = branch_dir / "model.pt"
    torch.save(
        {
            "schema": "operator_training_role_case_cv_v1",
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
        checkpoint_path,
    )
    _write_json(branch_dir / "training_history.json", history)
    truth = data["fields"][validation_rows]
    groups = data["parameter_groups"][validation_rows]
    hashes = data["case_hashes"][validation_rows]
    stages = data["stages"][validation_rows]
    np.savez_compressed(
        branch_dir / "validation_predictions.npz",
        prediction=prediction,
        truth=truth,
        parameter_group=groups,
        case_sha256=hashes,
        stage=stages,
    )
    metrics = {
        "status": "completed_training_role_neural_fold",
        "model": name,
        "fold": fold["fold"],
        "seed": seed,
        "updates": UPDATES,
        "training_seconds": training_seconds,
        "parameter_count": parameter_count,
        "training_case_hashes": fold["training_case_hashes"],
        "validation_cases": fold["validation_cases"],
        "validation": _score_full(prediction, truth, groups, hashes, stages),
        "training_loss_first": history[0]["loss"],
        "training_loss_last": history[-1]["loss"],
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "protocol_sha256": protocol_sha256,
        "fresh_solver_calls": 0,
    }
    _write_json(branch_dir / "metrics.json", metrics)
    return metrics


def _pool(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    return _score_full(
        np.concatenate([row["prediction"] for row in rows], axis=0),
        np.concatenate([row["truth"] for row in rows], axis=0),
        np.concatenate([row["parameter_group"] for row in rows], axis=0),
        np.concatenate([row["case_sha256"].astype(str) for row in rows], axis=0),
        np.concatenate([row["stage"] for row in rows], axis=0),
    )


def _mean_sd(values: list[float]) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": [float(value) for value in values],
    }


def _summary(output: Path, data: dict[str, Any], folds: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for name in ("POD_Ridge", *MODEL_CONFIGS.keys()):
        seeds = (None,) if name == "POD_Ridge" else SEEDS
        seed_scores = {}
        parameter_scores = {}
        stage_scores = {}
        by_case_scores = {}
        for seed in seeds:
            rows = []
            for fold in folds:
                if name == "POD_Ridge":
                    directory = output / "pod_ridge" / f"fold_{fold['fold']:02d}"
                else:
                    directory = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                with np.load(directory / "validation_predictions.npz", allow_pickle=False) as archive:
                    rows.append({key: archive[key] for key in archive.files})
            pooled = _pool(rows)
            seed_key = "deterministic" if seed is None else str(seed)
            seed_scores[seed_key] = {
                key: pooled[key]
                for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
            }
            parameter_scores[seed_key] = pooled["by_parameter"]
            stage_scores[seed_key] = pooled["by_stage"]
            by_case_scores[seed_key] = pooled["by_case"]
        if name == "POD_Ridge":
            aggregate = seed_scores["deterministic"]
            param_summary = parameter_scores["deterministic"]
            stage_summary = stage_scores["deterministic"]
            architecture = "Training-fold POD basis (rank 16) with Ridge coefficient regression"
            parameter_count = None
        else:
            metric_names = ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
            aggregate = {
                metric: _mean_sd([seed_scores[str(seed)][metric] for seed in SEEDS])
                for metric in metric_names
            }
            param_summary = {
                group: {
                    metric: _mean_sd(
                        [parameter_scores[str(seed)][group][metric] for seed in SEEDS]
                    )
                    for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
                }
                for group in ("1", "2")
            }
            stage_summary = {
                stage: {
                    metric: _mean_sd([stage_scores[str(seed)][stage][metric] for seed in SEEDS])
                    for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
                }
                for stage in ("2", "4")
            }
            architecture = MODEL_CONFIGS[name]["family"]
            parameter_count = _parameter_count(_make_model(name, CONTEXT_WIDTH + 202))
        models[name] = {
            "family": architecture,
            "trainable_parameters": parameter_count,
            "seed_pooled_oof_scores": seed_scores,
            "pooled_oof_score": aggregate,
            "parameter_group_oof_score": param_summary,
            "stage_oof_score": stage_summary,
            "case_oof_scores_by_hash": by_case_scores,
        }
    return {
        "status": "completed_training_role_operator_case_cv",
        "protocol_sha256": _sha256_file(output / "protocol.json"),
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "training_case_count": data["training_case_count"],
        "training_field_count": data["training_field_count"],
        "original_role_counts": data["role_counts"],
        "fold_count": len(folds),
        "neural_fit_count": len(MODEL_CONFIGS) * len(folds) * len(SEEDS),
        "POD_Ridge_fit_count": len(folds),
        "updates_per_neural_fit": UPDATES,
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "models": models,
        "total_wall_seconds": float(wall_seconds),
        "decision": "Internal training-role cross-validation only; no checkpoint promotion and no calibration/test evaluation.",
    }


def _verify_existing(output: Path, *, persist: bool) -> dict[str, Any]:
    data = _load_training_only()
    folds = _folds(data)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if protocol["data_contract"]["dataset_file_sha256"] != data["dataset_file_sha256"]:
        raise ValueError("dataset artifact hashes differ from the saved protocol")
    protocol_sha = _sha256_file(output / "protocol.json")
    verified_neural = 0
    verified_pod = 0
    maximum_difference = 0.0
    for fold in folds:
        train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
        train_input, validation_input, _ = _inputs(
            data["initial"][train_rows],
            data["initial"][validation_rows],
            data["conditions"][train_rows],
            data["conditions"][validation_rows],
        )
        truth = data["fields"][validation_rows]
        groups = data["parameter_groups"][validation_rows]
        hashes = data["case_hashes"][validation_rows]
        stages = data["stages"][validation_rows]

        pod_dir = output / "pod_ridge" / f"fold_{fold['fold']:02d}"
        pod_metrics = json.loads((pod_dir / "metrics.json").read_text(encoding="utf-8"))
        pod_path = pod_dir / "parameters.npz"
        if pod_metrics["protocol_sha256"] != protocol_sha or pod_metrics["parameters_sha256"] != _sha256_file(pod_path):
            raise ValueError(f"POD/Ridge provenance mismatch in fold {fold['fold']}")
        with np.load(pod_path, allow_pickle=False) as archive:
            parameters = {key: archive[key] for key in archive.files}
        pod_prediction = _predict_pod_ridge(validation_input, data["initial"][validation_rows], parameters)
        with np.load(pod_dir / "validation_predictions.npz", allow_pickle=False) as archive:
            if not np.array_equal(archive["truth"], truth) or not np.array_equal(archive["parameter_group"], groups):
                raise ValueError("POD/Ridge saved fold labels differ from training-role data")
            if not np.array_equal(archive["case_sha256"].astype(str), hashes) or not np.array_equal(archive["stage"], stages):
                raise ValueError("POD/Ridge saved fold assignment differs from the frozen fold")
            difference = float(np.max(np.abs(pod_prediction - archive["prediction"])))
            maximum_difference = max(maximum_difference, difference)
            if difference > REPLAY_TOLERANCE:
                raise ValueError(f"POD/Ridge replay failed in fold {fold['fold']}: {difference}")
        replay_score = _score_full(pod_prediction, truth, groups, hashes, stages)
        _check_score(replay_score, pod_metrics["validation"], f"POD_Ridge/fold_{fold['fold']}")
        verified_pod += 1

        target_scale = np.sqrt(
            np.mean(
                np.square(data["fields"][train_rows] - data["initial"][train_rows, :, None, :]),
                axis=(0, 2, 3),
            )
        ).clip(min=0.1)
        for name in MODEL_CONFIGS:
            trunk = _coordinates(fourier=name == "fourier_feature_operator")
            for seed in SEEDS:
                directory = output / "neural" / name / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                checkpoint_path = directory / "model.pt"
                if metrics["protocol_sha256"] != protocol_sha or metrics["checkpoint_sha256"] != _sha256_file(checkpoint_path):
                    raise ValueError(f"neural checkpoint provenance mismatch for {name}, fold {fold['fold']}, seed {seed}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                if payload["schema"] != "operator_training_role_case_cv_v1" or payload["model"] != name:
                    raise ValueError("neural checkpoint schema/model mismatch")
                if payload["fold"] != fold["fold"] or payload["seed"] != seed or payload["updates"] != UPDATES:
                    raise ValueError("neural checkpoint fold/seed/update metadata mismatch")
                model = _make_model(name, int(payload["input_dim"]))
                model.load_state_dict(payload["state_dict"])
                prediction = _prediction(model, _torch64(validation_input), data["initial"][validation_rows], target_scale, trunk)
                with np.load(directory / "validation_predictions.npz", allow_pickle=False) as archive:
                    if not np.array_equal(archive["truth"], truth):
                        raise ValueError("saved neural validation targets differ from training-role fields")
                    if not np.array_equal(archive["parameter_group"], groups) or not np.array_equal(archive["stage"], stages):
                        raise ValueError("saved neural group/stage labels differ from the frozen fold")
                    if not np.array_equal(archive["case_sha256"].astype(str), hashes):
                        raise ValueError("saved neural case assignment differs from the frozen fold")
                    difference = float(np.max(np.abs(prediction - archive["prediction"])))
                    maximum_difference = max(maximum_difference, difference)
                    if difference > REPLAY_TOLERANCE:
                        raise ValueError(f"neural checkpoint replay failed for {name}, fold {fold['fold']}, seed {seed}")
                _check_score(
                    _score_full(prediction, truth, groups, hashes, stages),
                    metrics["validation"],
                    f"{name}/fold_{fold['fold']}/seed_{seed}",
                )
                verified_neural += 1

    expected_neural = len(MODEL_CONFIGS) * len(folds) * len(SEEDS)
    if verified_neural != expected_neural or verified_pod != len(folds):
        raise ValueError("verification did not cover every model/fold checkpoint")
    report = {
        "status": "verified_training_role_operator_case_cv",
        "protocol_sha256": protocol_sha,
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "verified_neural_checkpoints": verified_neural,
        "verified_POD_Ridge_folds": verified_pod,
        "maximum_replay_difference": maximum_difference,
        "replay_tolerance": REPLAY_TOLERANCE,
        "calibration_and_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    if persist:
        _write_json(output / "verification.json", report)
    return report


def _check_score(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K"):
        if not math.isclose(float(actual[key]), float(expected[key]), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"replayed metric mismatch for {label}/{key}")


def _estimate_runtime(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    reference_seconds: dict[str, float] = {name: 0.0 for name in MODEL_CONFIGS}
    reference_counts: dict[str, int] = {name: 0 for name in MODEL_CONFIGS}
    for metrics_path in (REFERENCE_RUN / "neural").rglob("metrics.json"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        name = str(metrics["model"])
        if name in reference_seconds:
            reference_seconds[name] += float(metrics["training_seconds"])
            reference_counts[name] += 1
    if any(count == 0 for count in reference_counts.values()):
        raise ValueError("reference fit timings are incomplete; cannot estimate the run budget")
    mean_training_rows = float(np.mean([len(fold["training_rows"]) for fold in folds]))
    reference_training_rows = 24.0
    estimate_seconds = sum(
        reference_seconds[name]
        * (len(folds) * len(SEEDS) / reference_counts[name])
        * (mean_training_rows / reference_training_rows)
        for name in MODEL_CONFIGS
    )
    estimate_seconds *= 1.25  # inference, POD baselines, checkpoint serialization and verification
    return {
        "reference_fit_counts": reference_counts,
        "reference_training_rows_per_fold": int(reference_training_rows),
        "mean_training_rows_per_fold": mean_training_rows,
        "projected_cpu_minutes_with_25pct_overhead": float(estimate_seconds / 60.0),
        "estimate_method": "Measured neural fit seconds from the matched 8-case screen, scaled by fold count and training rows, plus 25 percent for POD, replay and overhead.",
    }


def _preflight(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"output exists; refusing to overwrite: {output}")
    data = _load_training_only()
    folds = _folds(data)
    runtime = _estimate_runtime(data, folds)
    return {
        "status": "passed_training_role_operator_case_cv_preflight",
        "output": str(output),
        "training_cases": data["training_case_count"],
        "field_records": data["training_field_count"],
        "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
        "fold_count": len(folds),
        "validation_case_counts": [fold["validation_case_count"] for fold in folds],
        "neural_fit_count": len(MODEL_CONFIGS) * len(folds) * len(SEEDS),
        "POD_Ridge_fit_count": len(folds),
        "updates_per_neural_fit": UPDATES,
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "runtime_estimate": runtime,
    }


def run(output: Path) -> dict[str, Any]:
    preflight = _preflight(output)
    data = _load_training_only()
    folds = _folds(data)
    output.mkdir(parents=True, exist_ok=False)
    protocol = _protocol(data, folds)
    protocol["runtime_estimate"] = preflight["runtime_estimate"]
    _write_json(output / "protocol.json", protocol)
    protocol_sha256 = _sha256_file(output / "protocol.json")
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for fold in folds:
            _fit_pod_ridge(fold=fold, data=data, output=output, protocol_sha256=protocol_sha256)
            for name in MODEL_CONFIGS:
                for seed in SEEDS:
                    _fit_neural_one(
                        name=name,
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
    verification = _verify_existing(output, persist=True)
    summary["verification"] = verification
    _write_json(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "total_wall_seconds": wall_seconds,
        "neural_fit_count": summary["neural_fit_count"],
        "POD_Ridge_fit_count": summary["POD_Ridge_fit_count"],
        "verified_neural_checkpoints": verification["verified_neural_checkpoints"],
        "verified_POD_Ridge_folds": verification["verified_POD_Ridge_folds"],
        "maximum_replay_difference": verification["maximum_replay_difference"],
        "output": str(output),
        "calibration_and_test_fields_read": False,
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
        raise ValueError("study output must stay inside the repository workspace") from error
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

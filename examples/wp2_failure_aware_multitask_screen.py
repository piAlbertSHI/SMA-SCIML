"""Screen masked regression with a separate source-status task for WP2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch import nn

from examples.wp2_parameter_stratified_scalar_cv import (
    DATA_PATH, EPOCHS, LABEL_PATH, MEMBERS, SEEDS, make_folds, read_inputs,
    row_indices, sha256_file, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1"
DEFAULT_OUTPUT = "evidence/local_studies/wp2_failure_aware_multitask_20261202_r1"
FOLD_SEED = 20261202
HIDDEN = 32
LAMBDA_VALUES = (0.1, 0.5)
METHODS = (
    "all_row_regression",
    "valid_only_regression",
    "masked_regression_control",
    "masked_multitask_lambda_0p1",
    "masked_multitask_lambda_0p5",
)
MULTITASK_METHODS = METHODS[-2:]


class SharedMultiTaskMLP(nn.Module):
    """Shared 7-32-32 trunk, with separate six-target and status heads."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(7, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
        )
        self.regression_head = nn.Linear(HIDDEN, 6)
        self.invalid_status_head = nn.Linear(HIDDEN, 1)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.trunk(values)
        return self.regression_head(latent), self.invalid_status_head(latent).squeeze(-1)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def invalid_flags(data: dict[str, Any], indices: np.ndarray) -> np.ndarray:
    return np.asarray([
        data["labels"][data["ids"][i]] != "valid_physics_case" for i in indices
    ], dtype=np.float64)


def build_folds(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep the established valid-case OOF map and fold every invalid train row."""
    base_folds = make_folds(data)
    train_ix = np.flatnonzero(data["split"] == "train")
    valid = np.asarray([
        i for i in train_ix
        if data["labels"][data["ids"][i]] == "valid_physics_case"
    ], dtype=int)
    invalid = np.asarray([i for i in train_ix if i not in set(valid.tolist())], dtype=int)
    if (len(train_ix), len(valid), len(invalid)) != (37, 29, 8):
        raise ValueError("Frozen train-role counts changed; stop and diagnose before fitting")

    fold_invalid: list[list[int]] = [[] for _ in range(4)]
    fold_invalid_group_counts = [dict.fromkeys((1, 2), 0) for _ in range(4)]
    rng = np.random.default_rng(FOLD_SEED)
    strata: list[tuple[int, str, np.ndarray]] = []
    for group in (1, 2):
        group_rows = invalid[data["groups"][invalid] == group]
        statuses = sorted({data["labels"][data["ids"][i]] for i in group_rows})
        for status in statuses:
            members = np.asarray([
                i for i in group_rows if data["labels"][data["ids"][i]] == status
            ], dtype=int)
            strata.append((group, status, members))
    strata.sort(key=lambda item: (-len(item[2]), item[0], item[1]))
    for group, _status, members in strata:
        members = members.copy()
        rng.shuffle(members)
        for index in members:
            counts = np.asarray([len(rows) for rows in fold_invalid], dtype=int)
            group_counts = np.asarray([
                fold_invalid_group_counts[k][group] for k in range(4)
            ], dtype=int)
            candidates = np.flatnonzero(
                (counts == counts.min()) & (group_counts == group_counts.min())
            )
            chosen = int(rng.choice(candidates))
            fold_invalid[chosen].append(int(index))
            fold_invalid_group_counts[chosen][group] += 1

    all_train_ids = set(data["ids"][train_ix].tolist())
    records: list[dict[str, Any]] = []
    valid_seen: set[int] = set()
    all_seen: set[int] = set()
    for fold_index, base in enumerate(base_folds):
        valid_val_ix = row_indices(data, base["validation_case_ids"])
        invalid_val_ix = np.asarray(sorted(fold_invalid[fold_index]), dtype=int)
        val_ix = np.sort(np.concatenate([valid_val_ix, invalid_val_ix]))
        train_fold_ix = np.asarray([i for i in train_ix if i not in set(val_ix.tolist())], dtype=int)
        valid_train_ix = np.asarray([
            i for i in train_fold_ix
            if data["labels"][data["ids"][i]] == "valid_physics_case"
        ], dtype=int)
        if len(invalid_val_ix) != 2:
            raise ValueError("Each status fold must hold out exactly two non-valid rows")
        if set(val_ix.tolist()) & set(train_fold_ix.tolist()):
            raise ValueError("Fold training and validation rows overlap")
        if not set(data["ids"][train_fold_ix].tolist()).issubset(all_train_ids):
            raise ValueError("Fold training rows escaped the original train role")
        valid_seen.update(valid_val_ix.tolist())
        all_seen.update(val_ix.tolist())
        group_counts = {
            f"Parameter {group}": int(np.sum(data["groups"][val_ix] == group))
            for group in (1, 2)
        }
        invalid_group_counts = {
            f"Parameter {group}": int(np.sum(data["groups"][invalid_val_ix] == group))
            for group in (1, 2)
        }
        records.append({
            "fold": fold_index + 1,
            "validation_case_ids": data["ids"][val_ix].tolist(),
            "validation_valid_case_ids": data["ids"][valid_val_ix].tolist(),
            "validation_nonvalid_case_ids": data["ids"][invalid_val_ix].tolist(),
            "validation_group_counts": group_counts,
            "validation_nonvalid_group_counts": invalid_group_counts,
            "training_case_ids": data["ids"][train_fold_ix].tolist(),
            "training_valid_case_ids": data["ids"][valid_train_ix].tolist(),
            "training_count": int(len(train_fold_ix)),
            "training_valid_count": int(len(valid_train_ix)),
            "training_nonvalid_count": int(len(train_fold_ix) - len(valid_train_ix)),
        })
    if valid_seen != set(valid.tolist()) or all_seen != set(train_ix.tolist()):
        raise ValueError("Fold map does not score every train-role case exactly once")
    return records


def new_model(seed: int) -> SharedMultiTaskMLP:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return SharedMultiTaskMLP().double()


def fit_checkpoint(data: dict[str, Any], fold: dict[str, Any], method: str,
                   seed: int, checkpoint_path: Path) -> dict[str, Any]:
    train_ix = row_indices(data, fold["training_case_ids"])
    valid_train_ix = row_indices(data, fold["training_valid_case_ids"])
    all_row = method == "all_row_regression"
    valid_only = method == "valid_only_regression"
    multitask = method in MULTITASK_METHODS
    regression_ix = train_ix if all_row else valid_train_ix
    scaler_ix = valid_train_ix if valid_only else train_ix
    x_scaler = StandardScaler().fit(data["x"][scaler_ix])
    y_scaler = StandardScaler().fit(data["y"][regression_ix])
    x_reg = torch.as_tensor(x_scaler.transform(data["x"][regression_ix]), dtype=torch.float64)
    y_reg = torch.as_tensor(y_scaler.transform(data["y"][regression_ix]), dtype=torch.float64)
    x_class = torch.as_tensor(x_scaler.transform(data["x"][train_ix]), dtype=torch.float64)
    y_class = torch.as_tensor(invalid_flags(data, train_ix), dtype=torch.float64)
    if multitask and (len(x_class) != fold["training_count"] or len(x_reg) != fold["training_valid_count"]):
        raise ValueError("Masked task row counts do not match the declared training fold")

    if method.endswith("0p1"):
        status_weight = LAMBDA_VALUES[0]
    elif method.endswith("0p5"):
        status_weight = LAMBDA_VALUES[1]
    else:
        status_weight = 0.0

    nets: list[SharedMultiTaskMLP] = []
    member_seeds = [seed + 1009 * member for member in range(MEMBERS)]
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for member_seed in member_seeds:
            model = new_model(member_seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
            for _epoch in range(EPOCHS):
                optimizer.zero_grad(set_to_none=True)
                reg_pred, invalid_logit = model(x_reg)
                regression_loss = torch.mean((reg_pred - y_reg) ** 2)
                if multitask:
                    status_logit = model(x_class)[1]
                    status_loss = nn.functional.binary_cross_entropy_with_logits(status_logit, y_class)
                    loss = regression_loss + status_weight * status_loss
                else:
                    loss = regression_loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in {method}, fold {fold['fold']}, seed {seed}")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()
            model.eval()
            nets.append(model)
    finally:
        torch.set_num_threads(previous_threads)

    payload = {
        "learning_only": True,
        "method": method,
        "fold": fold["fold"],
        "seed": seed,
        "member_seeds": member_seeds,
        "epochs": EPOCHS,
        "members": MEMBERS,
        "hidden_width": HIDDEN,
        "status_loss_weight": status_weight,
        "training_case_ids": fold["training_case_ids"],
        "regression_case_ids": data["ids"][regression_ix].tolist(),
        "scaler_case_ids": data["ids"][scaler_ix].tolist(),
        "status_case_ids": fold["training_case_ids"] if multitask else [],
        "x_mean": torch.as_tensor(x_scaler.mean_, dtype=torch.float64),
        "x_scale": torch.as_tensor(x_scaler.scale_, dtype=torch.float64),
        "y_mean": torch.as_tensor(y_scaler.mean_, dtype=torch.float64),
        "y_scale": torch.as_tensor(y_scaler.scale_, dtype=torch.float64),
        "state_dicts": [net.state_dict() for net in nets],
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("xb") as stream:
        torch.save(payload, stream)
    return payload


def predict_payload(payload: dict[str, Any], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_mean = payload["x_mean"].numpy()
    x_scale = payload["x_scale"].numpy()
    y_mean = payload["y_mean"].numpy()
    y_scale = payload["y_scale"].numpy()
    tx = torch.as_tensor((np.asarray(x, dtype=np.float64) - x_mean) / x_scale,
                         dtype=torch.float64)
    member_predictions: list[np.ndarray] = []
    member_probabilities: list[np.ndarray] = []
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for state in payload["state_dicts"]:
            model = SharedMultiTaskMLP().double()
            model.load_state_dict(state)
            model.eval()
            reg, invalid_logit = model(tx)
            member_predictions.append(reg.numpy() * y_scale + y_mean)
            member_probabilities.append(torch.sigmoid(invalid_logit).numpy())
    return np.stack(member_predictions), np.stack(member_probabilities)


def load_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("learning_only") is not True:
        raise ValueError(f"Unexpected checkpoint authority marker: {path}")
    return payload


def regression_metrics(predictions: np.ndarray, truth: np.ndarray,
                       groups: np.ndarray, targets: list[str]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    scopes = {"all_valid_oof": np.ones(len(groups), dtype=bool),
              "Parameter 1": groups == 1, "Parameter 2": groups == 2}
    for scope, mask in scopes.items():
        output[scope] = {}
        for method_index, method in enumerate(METHODS):
            output[scope][method] = {}
            for metric in ("rmse", "mae"):
                per_seed: list[np.ndarray] = []
                for seed_index in range(len(SEEDS)):
                    error = predictions[method_index, seed_index, mask] - truth[mask]
                    score = (np.sqrt(np.mean(error ** 2, axis=0)) if metric == "rmse"
                             else np.mean(np.abs(error), axis=0))
                    per_seed.append(score)
                matrix = np.stack(per_seed)
                mean = matrix.mean(axis=0)
                sd = matrix.std(axis=0, ddof=1)
                output[scope][method][metric] = {
                    target: {"mean_over_seeds": float(mean[i]),
                             "seed_sd": float(sd[i]),
                             "values_by_seed": matrix[:, i].tolist()}
                    for i, target in enumerate(targets)
                }
    return output


def binary_metrics(probabilities: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for method, per_seed in probabilities.items():
        values = []
        for scores in per_seed:
            values.append({
                "average_precision": float(average_precision_score(truth, scores)),
                "roc_auc": float(roc_auc_score(truth, scores)),
                "brier_score": float(brier_score_loss(truth, scores)),
                "balanced_accuracy_at_0p5": float(balanced_accuracy_score(truth, scores >= 0.5)),
            })
        output[method] = {
            metric: {
                "mean_over_seeds": float(np.mean([v[metric] for v in values])),
                "seed_sd": float(np.std([v[metric] for v in values], ddof=1)) if len(values) > 1 else 0.0,
                "values_by_seed": [v[metric] for v in values],
            }
            for metric in values[0]
        }
    return output


def make_protocol(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    train_ix = np.flatnonzero(data["split"] == "train")
    status_counts: dict[str, dict[str, int]] = {}
    for group in (1, 2):
        group_rows = [i for i in train_ix if data["groups"][i] == group]
        labels = sorted({data["labels"][data["ids"][i]] for i in group_rows})
        status_counts[f"Parameter {group}"] = {
            "valid_physics_case": sum(data["labels"][data["ids"][i]] == "valid_physics_case" for i in group_rows),
            **{status: sum(data["labels"][data["ids"][i]] == status for i in group_rows)
               for status in labels if status != "valid_physics_case"},
        }
    baseline_files = {"protocol": BASELINE / "protocol.json",
                      "predictions": BASELINE / "predictions.npz"}
    return {
        "status": "prepared_wp2_failure_aware_multitask_screen",
        "purpose": "Compare masked physics-valid scalar regression plus a separate source-status head against same-fold regression baselines.",
        "source_hashes": {
            "scalar_data": sha256_file(DATA_PATH),
            "failure_label_reconciliation": sha256_file(LABEL_PATH),
            "reference_protocol": sha256_file(baseline_files["protocol"]),
            "reference_predictions": sha256_file(baseline_files["predictions"]),
            "implementation": sha256_file(Path(__file__)),
        },
        "cohort": {
            "original_role_used": "train only",
            "train_case_count": int(len(train_ix)),
            "valid_regression_case_count": 29,
            "nonvalid_source_status_case_count": 8,
            "parameter_group_labels": {
                "Parameter 1": "first binary parameter indicator in the archived input matrix",
                "Parameter 2": "second binary parameter indicator in the archived input matrix",
            },
            "source_status_counts_by_parameter_group": status_counts,
            "failure_subtypes_collapsed_for_auxiliary_task": True,
            "failure_subtype_interpretation": "The binary target is valid_physics_case versus any other reconciled source status. It is not an independently observed physical failure endpoint.",
        },
        "data_use": {
            "calibration_rows_used": False,
            "test_rows_used": False,
            "formal_regression_targets": data["targets"][:5],
            "auxiliary_regression_target": data["targets"][5],
            "invalid_rows_receive_regression_loss": False,
            "all_training_rows_receive_status_loss_in_multitask_methods": True,
            "fresh_physical_solver_calls": 0,
        },
        "folding": {
            "method": "Four-fold train-role OOF; preserve the frozen 29-valid-case Parameter 1/Parameter 2 fold map and distribute all eight nonvalid rows exactly once, balanced to two per fold.",
            "seed": FOLD_SEED,
            "folds": folds,
            "scored_valid_cases": 29,
            "scored_source_status_cases": 37,
        },
        "model": {
            "shared_architecture": "7 -> 32 -> 32 shared SiLU trunk; 6-output scalar regression head; separate 1-logit invalid-source-status head",
            "members_per_seed": MEMBERS,
            "epochs": EPOCHS,
            "seeds": list(SEEDS),
            "optimizer": "AdamW(lr=0.002, weight_decay=0.0001), gradient norm clip 10",
            "numeric_precision": "float64 CPU",
            "status_loss": "unweighted binary cross-entropy on all training rows in the fold",
            "status_loss_weights": list(LAMBDA_VALUES),
            "regression_scaling": "StandardScaler fit on each method's permitted fitting rows; masked methods fit targets on valid training rows only",
        },
        "methods": {
            "all_row_regression": "Regression loss on all training rows, including reconciled nonvalid source statuses.",
            "valid_only_regression": "Regression loss and input/output scaling use valid training rows only.",
            "masked_regression_control": "Regression loss uses valid training rows; input scaling uses all training rows; status loss is disabled.",
            "masked_multitask_lambda_0p1": "Masked valid-only regression plus 0.1 times source-status BCE.",
            "masked_multitask_lambda_0p5": "Masked valid-only regression plus 0.5 times source-status BCE.",
            "logistic_status_baseline": "Fold-local StandardScaler plus balanced LogisticRegression(C=1.0) on the same binary source-status target.",
            "constant_status_baseline": "Fold-local training prevalence of nonvalid source status.",
        },
    }


def logistic_oof(data: dict[str, Any], folds: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    train_ids = data["ids"][data["split"] == "train"].tolist()
    train_ix = row_indices(data, train_ids)
    lookup = {case_id: position for position, case_id in enumerate(train_ids)}
    scores = np.full(len(train_ids), np.nan, dtype=float)
    prevalence = np.full(len(train_ids), np.nan, dtype=float)
    target = invalid_flags(data, train_ix)
    for fold in folds:
        validation_ids = fold["validation_case_ids"]
        validation_ix = row_indices(data, validation_ids)
        train_fold_ix = row_indices(data, fold["training_case_ids"])
        validation_positions = np.asarray([lookup[case_id] for case_id in validation_ids], dtype=int)
        scaler = StandardScaler().fit(data["x"][train_fold_ix])
        model = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000)
        model.fit(scaler.transform(data["x"][train_fold_ix]), invalid_flags(data, train_fold_ix).astype(int))
        scores[validation_positions] = model.predict_proba(scaler.transform(data["x"][validation_ix]))[:, 1]
        prevalence[validation_positions] = float(invalid_flags(data, train_fold_ix).mean())
    if not np.isfinite(scores).all() or not np.isfinite(prevalence).all():
        raise ValueError("Logistic or prevalence baseline did not cover every train-role row")
    return scores, prevalence


def write_regression_csv(path: Path, data: dict[str, Any], valid_ids: list[str],
                         predictions: np.ndarray) -> None:
    ix = row_indices(data, valid_ids)
    rows = []
    for position, case_id in enumerate(valid_ids):
        row: dict[str, Any] = {
            "case_id": case_id,
            "parameter_group": f"Parameter {int(data['groups'][ix[position]])}",
            "fold": int(data["fold_by_case"][case_id]),
        }
        for target_index, target in enumerate(data["targets"]):
            row[f"truth__{target}"] = float(data["y"][ix[position], target_index])
            for method_index, method in enumerate(METHODS):
                values = predictions[method_index, :, position, target_index]
                row[f"{method}__{target}__mean"] = float(values.mean())
                row[f"{method}__{target}__seed_sd"] = float(values.std(ddof=1))
        rows.append(row)
    write_csv(path, list(rows[0]), rows)


def write_status_csv(path: Path, data: dict[str, Any], train_ids: list[str],
                     status_prob: np.ndarray, logistic_prob: np.ndarray,
                     prevalence_prob: np.ndarray) -> None:
    train_ix = row_indices(data, train_ids)
    rows: list[dict[str, Any]] = []
    for position, case_id in enumerate(train_ids):
        row: dict[str, Any] = {
            "case_id": case_id,
            "parameter_group": f"Parameter {int(data['groups'][train_ix[position]])}",
            "source_status": data["labels"][case_id],
            "nonvalid_status_target": int(data["labels"][case_id] != "valid_physics_case"),
            "fold": int(data["fold_by_case"][case_id]),
            "balanced_logistic_probability": float(logistic_prob[position]),
            "fold_training_prevalence": float(prevalence_prob[position]),
        }
        for method_index, method in enumerate(MULTITASK_METHODS):
            values = status_prob[method_index, :, position]
            row[f"{method}__mean_probability"] = float(values.mean())
            row[f"{method}__seed_sd"] = float(values.std(ddof=1))
        rows.append(row)
    write_csv(path, list(rows[0]), rows)


def verify(output: Path) -> dict[str, Any]:
    data = read_inputs()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "prepared_wp2_failure_aware_multitask_screen":
        raise ValueError("Unexpected study protocol status")
    source_hashes = protocol["source_hashes"]
    expected_hashes = {
        "scalar_data": DATA_PATH,
        "failure_label_reconciliation": LABEL_PATH,
        "reference_protocol": BASELINE / "protocol.json",
        "reference_predictions": BASELINE / "predictions.npz",
        "implementation": Path(__file__),
    }
    for name, path in expected_hashes.items():
        if source_hashes[name] != sha256_file(path):
            raise ValueError(f"Source/implementation hash mismatch: {name}")
    folds = protocol["folding"]["folds"]
    train_ids = data["ids"][data["split"] == "train"].tolist()
    valid_ids = [case_id for case_id in train_ids
                 if data["labels"][case_id] == "valid_physics_case"]
    train_ix = row_indices(data, train_ids)
    valid_ix = row_indices(data, valid_ids)
    archive = np.load(output / "predictions.npz", allow_pickle=False)
    arrays = {name: archive[name].copy() for name in archive.files}
    if arrays["train_case_ids"].astype(str).tolist() != train_ids:
        raise ValueError("Saved train-role case order changed")
    if arrays["valid_case_ids"].astype(str).tolist() != valid_ids:
        raise ValueError("Saved valid regression case order changed")
    if not np.array_equal(arrays["regression_truth"], data["y"][valid_ix]):
        raise ValueError("Saved regression truths differ from source rows")
    if not np.array_equal(arrays["status_truth"], invalid_flags(data, train_ix).astype(int)):
        raise ValueError("Saved status labels differ from reconciled source labels")
    expected_shape = (len(METHODS), len(SEEDS), len(valid_ids), len(data["targets"]))
    if arrays["regression_predictions"].shape != expected_shape:
        raise ValueError(f"Regression prediction shape mismatch: {arrays['regression_predictions'].shape}")
    if arrays["status_probabilities"].shape != (len(MULTITASK_METHODS), len(SEEDS), len(train_ids)):
        raise ValueError("Status prediction shape mismatch")

    fold_map: dict[str, int] = {}
    validation_sets: dict[int, set[str]] = {}
    for fold in folds:
        fold_number = int(fold["fold"])
        validation_sets[fold_number] = set(fold["validation_case_ids"])
        if len(fold["validation_nonvalid_case_ids"]) != 2:
            raise ValueError("Invalid source-status fold size")
        if set(fold["training_case_ids"]) & validation_sets[fold_number]:
            raise ValueError("Training and validation IDs overlap")
        if not set(fold["training_case_ids"]).issubset(set(train_ids)):
            raise ValueError("A fitting ID escaped the original train role")
        for case_id in fold["validation_case_ids"]:
            if case_id in fold_map:
                raise ValueError("A train-role case appears in more than one validation fold")
            fold_map[case_id] = fold_number
    if set(fold_map) != set(train_ids):
        raise ValueError("OOF folds do not cover every train-role case exactly once")
    if any(fold_map[case_id] != int(arrays["status_fold"][i])
           for i, case_id in enumerate(train_ids)):
        raise ValueError("Saved source-status folds differ from the protocol")

    replay_count = 0
    expected_reg_predictions = np.empty_like(arrays["regression_predictions"])
    expected_status_probabilities = np.empty_like(arrays["status_probabilities"])
    train_lookup = {case_id: position for position, case_id in enumerate(train_ids)}
    valid_lookup = {case_id: position for position, case_id in enumerate(valid_ids)}
    logistic_replay, prevalence_replay = logistic_oof(data, folds)
    if not np.array_equal(logistic_replay, arrays["logistic_status_probability"]):
        raise ValueError("Balanced logistic OOF replay differs")
    if not np.array_equal(prevalence_replay, arrays["fold_training_prevalence"]):
        raise ValueError("Fold-local prevalence baseline differs")

    for fold in folds:
        val_ids = fold["validation_case_ids"]
        val_ix = row_indices(data, val_ids)
        val_valid_ids = fold["validation_valid_case_ids"]
        val_valid_ix = row_indices(data, val_valid_ids)
        train_fold_ids = fold["training_case_ids"]
        expected_valid_train = set(fold["training_valid_case_ids"])
        for method_index, method in enumerate(METHODS):
            for seed_index, seed in enumerate(SEEDS):
                rel = Path("checkpoints") / method / f"fold_{int(fold['fold']):02d}_seed_{seed}.pt"
                payload = load_payload(output / rel)
                if payload["method"] != method or payload["fold"] != fold["fold"] or payload["seed"] != seed:
                    raise ValueError(f"Checkpoint identity mismatch: {rel}")
                if payload["training_case_ids"] != train_fold_ids:
                    raise ValueError(f"Checkpoint training cohort mismatch: {rel}")
                if set(payload["training_case_ids"]) & set(val_ids):
                    raise ValueError(f"Checkpoint includes a held-out case: {rel}")
                if method == "all_row_regression":
                    if set(payload["regression_case_ids"]) != set(train_fold_ids):
                        raise ValueError(f"All-row fit did not use all allowed rows: {rel}")
                elif set(payload["regression_case_ids"]) != expected_valid_train:
                    raise ValueError(f"Masked/valid-only regression used a nonvalid target: {rel}")
                expected_scalers = (set(fold["training_valid_case_ids"])
                                    if method == "valid_only_regression" else set(train_fold_ids))
                if set(payload["scaler_case_ids"]) != expected_scalers:
                    raise ValueError(f"Checkpoint scaler fit rows mismatch: {rel}")
                multitask = method in MULTITASK_METHODS
                if multitask and set(payload["status_case_ids"]) != set(train_fold_ids):
                    raise ValueError(f"Status loss did not use every permitted training row: {rel}")
                if not multitask and payload["status_case_ids"]:
                    raise ValueError(f"Status loss was unexpectedly enabled: {rel}")
                member_pred, member_prob = predict_payload(payload, data["x"][val_ix])
                pred = member_pred.mean(axis=0)
                if method_index == 0:
                    positions = np.asarray([valid_lookup[c] for c in val_valid_ids], dtype=int)
                    local = np.asarray([val_ids.index(c) for c in val_valid_ids], dtype=int)
                else:
                    positions = np.asarray([valid_lookup[c] for c in val_valid_ids], dtype=int)
                    local = np.asarray([val_ids.index(c) for c in val_valid_ids], dtype=int)
                expected_reg_predictions[method_index, seed_index, positions] = pred[local]
                if multitask:
                    mti = MULTITASK_METHODS.index(method)
                    positions_all = np.asarray([train_lookup[c] for c in val_ids], dtype=int)
                    expected_status_probabilities[mti, seed_index, positions_all] = member_prob.mean(axis=0)
                replay_count += 1
    if not np.array_equal(expected_reg_predictions, arrays["regression_predictions"]):
        raise ValueError("Checkpoint regression replay does not exactly reproduce saved predictions")
    if not np.array_equal(expected_status_probabilities, arrays["status_probabilities"]):
        raise ValueError("Checkpoint status replay does not exactly reproduce saved probabilities")

    status_probabilities = {
        method: arrays["status_probabilities"][i]
        for i, method in enumerate(MULTITASK_METHODS)
    }
    status_probabilities["balanced_logistic_baseline"] = arrays["logistic_status_probability"][None, :]
    status_probabilities["fold_prevalence_baseline"] = arrays["fold_training_prevalence"][None, :]
    reg_summary = regression_metrics(arrays["regression_predictions"], arrays["regression_truth"],
                                     arrays["parameter_group"], data["targets"])
    status_summary = binary_metrics(status_probabilities, arrays["status_truth"])
    if json.dumps(reg_summary, sort_keys=True) != json.dumps(summary["regression_metrics"], sort_keys=True):
        raise ValueError("Independently recomputed scalar regression metrics differ")
    if json.dumps(status_summary, sort_keys=True) != json.dumps(summary["source_status_metrics"], sort_keys=True):
        raise ValueError("Independently recomputed source-status metrics differ")
    return {
        "status": "verified_wp2_failure_aware_multitask_screen",
        "protocol_sha256": sha256_file(output / "protocol.json"),
        "summary_sha256": sha256_file(output / "summary.json"),
        "prediction_bundle_sha256": sha256_file(output / "predictions.npz"),
        "checkpoint_replays_exact": replay_count == len(METHODS) * len(folds) * len(SEEDS),
        "exact_checkpoint_replay_count": replay_count,
        "valid_train_role_regression_cases_scored_once": len(valid_ids),
        "all_train_role_source_status_cases_scored_once": len(train_ids),
        "nonvalid_rows_used_for_masked_regression": False,
        "calibration_or_test_rows_used": False,
        "fresh_physical_solver_calls": 0,
        "regression_metrics_recomputed": True,
        "source_status_metrics_recomputed": True,
        "logistic_status_oof_replayed": True,
    }


def run(output: Path) -> dict[str, Any]:
    output = output if output.is_absolute() else ROOT / output
    output = output.resolve()
    evidence_root = (ROOT / "evidence/local_studies").resolve()
    if not output.is_relative_to(evidence_root) or output == evidence_root:
        raise ValueError("Output must be below evidence/local_studies")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing study: {output}")
    data = read_inputs()
    folds = build_folds(data)
    data["fold_by_case"] = {
        case_id: int(fold["fold"]) for fold in folds for case_id in fold["validation_case_ids"]
    }
    protocol = make_protocol(data, folds)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)

    train_ids = data["ids"][data["split"] == "train"].tolist()
    valid_ids = [case_id for case_id in train_ids
                 if data["labels"][case_id] == "valid_physics_case"]
    train_ix = row_indices(data, train_ids)
    valid_ix = row_indices(data, valid_ids)
    regression_predictions = np.full((len(METHODS), len(SEEDS), len(valid_ids), len(data["targets"])),
                                     np.nan, dtype=np.float64)
    status_probabilities = np.full((len(MULTITASK_METHODS), len(SEEDS), len(train_ids)),
                                   np.nan, dtype=np.float64)
    valid_lookup = {case_id: position for position, case_id in enumerate(valid_ids)}
    train_lookup = {case_id: position for position, case_id in enumerate(train_ids)}
    started = time.monotonic()
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for fold in folds:
            val_ids = fold["validation_case_ids"]
            val_ix = row_indices(data, val_ids)
            val_valid_ids = fold["validation_valid_case_ids"]
            val_valid_ix = row_indices(data, val_valid_ids)
            valid_positions = np.asarray([valid_lookup[c] for c in val_valid_ids], dtype=int)
            valid_local = np.asarray([val_ids.index(c) for c in val_valid_ids], dtype=int)
            status_positions = np.asarray([train_lookup[c] for c in val_ids], dtype=int)
            for method_index, method in enumerate(METHODS):
                for seed_index, seed in enumerate(SEEDS):
                    checkpoint = output / "checkpoints" / method / f"fold_{int(fold['fold']):02d}_seed_{seed}.pt"
                    fit_checkpoint(data, fold, method, seed, checkpoint)
                    payload = load_payload(checkpoint)
                    member_pred, member_prob = predict_payload(payload, data["x"][val_ix])
                    regression_predictions[method_index, seed_index, valid_positions] = member_pred.mean(axis=0)[valid_local]
                    if method in MULTITASK_METHODS:
                        mti = MULTITASK_METHODS.index(method)
                        status_probabilities[mti, seed_index, status_positions] = member_prob.mean(axis=0)
    finally:
        torch.set_num_threads(old_threads)

    logistic_probability, fold_prevalence = logistic_oof(data, folds)
    if not np.isfinite(regression_predictions).all() or not np.isfinite(status_probabilities).all():
        raise ValueError("A held-out prediction is missing or non-finite")
    groups = data["groups"][valid_ix]
    status_truth = invalid_flags(data, train_ix).astype(int)
    regression_summary = regression_metrics(regression_predictions, data["y"][valid_ix], groups, data["targets"])
    status_dict = {method: status_probabilities[i] for i, method in enumerate(MULTITASK_METHODS)}
    status_dict["balanced_logistic_baseline"] = logistic_probability[None, :]
    status_dict["fold_prevalence_baseline"] = fold_prevalence[None, :]
    status_summary = binary_metrics(status_dict, status_truth)
    run_seconds = time.monotonic() - started
    summary = {
        "status": "completed_wp2_failure_aware_multitask_screen",
        "training_wall_seconds": run_seconds,
        "fit_count": len(METHODS) * len(folds) * len(SEEDS),
        "network_count": len(METHODS) * len(folds) * len(SEEDS) * MEMBERS,
        "fresh_physical_solver_calls": 0,
        "calibration_or_test_rows_used": False,
        "parameter_group_case_counts": {
            "valid_regression_oof": {
                "Parameter 1": int(np.sum(groups == 1)),
                "Parameter 2": int(np.sum(groups == 2)),
            },
            "all_source_status_oof": {
                f"Parameter {group}": int(np.sum(data["groups"][train_ix] == group))
                for group in (1, 2)
            },
        },
        "regression_metrics": regression_summary,
        "source_status_metrics": status_summary,
        "interpretation": "Training-role OOF screen only. The source-status target combines heterogeneous reconciled statuses and is not an independent physical-failure endpoint or calibrated acceptance probability.",
        "promotion": "No model is automatically promoted; confirm only after reviewing all formal targets, both parameter groups, seed variation and risk-screen trade-offs.",
    }
    np.savez_compressed(
        output / "predictions.npz",
        train_case_ids=np.asarray(train_ids, dtype=str),
        valid_case_ids=np.asarray(valid_ids, dtype=str),
        parameter_group=data["groups"][valid_ix],
        regression_fold=np.asarray([data["fold_by_case"][case_id] for case_id in valid_ids], dtype=int),
        status_fold=np.asarray([data["fold_by_case"][case_id] for case_id in train_ids], dtype=int),
        regression_truth=data["y"][valid_ix],
        regression_predictions=regression_predictions,
        status_truth=status_truth,
        status_probabilities=status_probabilities,
        logistic_status_probability=logistic_probability,
        fold_training_prevalence=fold_prevalence,
    )
    write_json(output / "summary.json", summary)
    write_regression_csv(output / "regression_oof.csv", data, valid_ids, regression_predictions)
    write_status_csv(output / "source_status_oof.csv", data, train_ids, status_probabilities,
                     logistic_probability, fold_prevalence)
    verification = verify(output)
    write_json(output / "verification.json", verification)
    return {"status": "completed_and_verified", "output": str(output),
            "fit_count": summary["fit_count"], "network_count": summary["network_count"],
            "training_wall_seconds": round(run_seconds, 3),
            "exact_checkpoint_replays": verification["exact_checkpoint_replay_count"],
            "physical_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    output = output if output.is_absolute() else ROOT / output
    result = verify(output.resolve()) if args.verify_only else run(output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

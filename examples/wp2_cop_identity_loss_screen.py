"""Screen a training-time COP identity penalty on existing train-role data.

The screen reuses the fixed four-fold, parameter-stratified WP2 training-role
split and compares the saved unconstrained ensemble with two predeclared
training-time penalty strengths. Calibration and test cases are never scored
or used for fitting. This is development evidence, not a new-design claim.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from examples.wp2_parameter_stratified_scalar_cv import (
    DATA_PATH,
    LABEL_PATH,
    POLICIES,
    ROOT,
    SEEDS,
    make_folds,
    read_inputs,
    row_indices,
    sha256_file,
    write_json,
)
from SciML.models.v12.learning_ensemble import LearningEnsemble


SOURCE = ROOT / "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_cop_identity_loss_20261202_r1"
LAMBDA_VALUES = (0.1, 0.5)
COP_INDEX, QCOOL_INDEX, WTOTAL_INDEX = 2, 0, 5
FORMAL_TARGET_INDICES = (0, 1, 2, 3, 4)
PARAMETER_LABELS = {1: "Parameter 1", 2: "Parameter 2"}
SCHEMA = "wp2_cop_identity_loss_screen_v1"


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _build_network(input_dim: int = 7, output_dim: int = 6) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, 32), nn.SiLU(), nn.Linear(32, 32),
        nn.SiLU(), nn.Linear(32, output_dim),
    ).double()


def _source_artifacts() -> dict[str, Path]:
    return {
        "scalar_data": DATA_PATH,
        "failure_label_audit": LABEL_PATH,
        "source_protocol": SOURCE / "protocol.json",
        "source_summary": SOURCE / "summary.json",
        "source_predictions": SOURCE / "predictions.npz",
        "source_cv_implementation": ROOT / "examples/wp2_parameter_stratified_scalar_cv.py",
        "ensemble_implementation": ROOT / "SciML/models/v12/learning_ensemble.py",
        "screen_implementation": Path(__file__).resolve(),
    }


def _load_source() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    missing = [name for name, path in _source_artifacts().items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required identity-screen sources are missing: {missing}")
    data = read_inputs()
    protocol = json.loads((SOURCE / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    with np.load(SOURCE / "predictions.npz", allow_pickle=False) as archive:
        predictions = {name: archive[name].copy() for name in archive.files}

    if protocol.get("status") != "prepared_wp2_parameter_stratified_train_role_cv":
        raise ValueError("Unexpected fixed-split source protocol")
    if summary.get("status") != "completed_wp2_parameter_stratified_train_role_cv":
        raise ValueError("The source OOF run is not marked complete")
    if int(summary.get("neural_fit_count", -1)) != 24:
        raise ValueError("The source OOF run does not contain the expected 24 baseline fits")
    if predictions["mlp_by_policy_seed"].shape != (2, 3, 29, 6):
        raise ValueError("Unexpected frozen baseline prediction shape")
    if not np.isfinite(predictions["mlp_by_policy_seed"]).all():
        raise ValueError("The frozen baseline contains nonfinite predictions")

    truth = np.asarray(data["y"], dtype=float)
    if not np.array_equal(truth[:, COP_INDEX], truth[:, QCOOL_INDEX] / truth[:, WTOTAL_INDEX]):
        raise ValueError("Source COP targets do not satisfy the recorded Qcool/work identity")
    if np.any(truth[:, WTOTAL_INDEX] <= 0):
        raise ValueError("The source total-work targets are not strictly positive")
    return data, protocol, summary, predictions


def _train_constrained(
    x: np.ndarray,
    y: np.ndarray,
    training_ids: list[str],
    *,
    seed: int,
    identity_strength: float,
) -> tuple[dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    if identity_strength <= 0 or not np.isfinite(identity_strength):
        raise ValueError("identity_strength must be finite and positive")
    if len(set(training_ids)) != len(training_ids) or len(training_ids) != len(x):
        raise ValueError("Training IDs must be unique and match the fitting rows")

    x_scaler = StandardScaler().fit(x)
    y_scaler = StandardScaler().fit(y)
    tx = torch.as_tensor(x_scaler.transform(x), dtype=torch.float64)
    ty = torch.as_tensor(y_scaler.transform(y), dtype=torch.float64)
    y_mean = torch.as_tensor(y_scaler.mean_, dtype=torch.float64)
    y_scale = torch.as_tensor(y_scaler.scale_, dtype=torch.float64)
    state_dicts: list[dict[str, torch.Tensor]] = []
    histories: list[dict[str, Any]] = []
    models: list[nn.Sequential] = []

    with torch.random.fork_rng(devices=[]):
        for member in range(3):
            member_seed = int(seed + 1009 * member)
            torch.manual_seed(member_seed)
            network = _build_network(x.shape[1], y.shape[1])
            optimizer = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=1e-4)
            losses: list[dict[str, float | int]] = []
            for epoch in range(300):
                optimizer.zero_grad(set_to_none=True)
                normalized_prediction = network(tx)
                raw_prediction = normalized_prediction * y_scale + y_mean
                task_loss = torch.mean((normalized_prediction - ty) ** 2)
                positive_work = F.softplus(raw_prediction[:, WTOTAL_INDEX]) + 1e-12
                identity_residual = (
                    raw_prediction[:, COP_INDEX]
                    - raw_prediction[:, QCOOL_INDEX] / positive_work
                ) / y_scale[COP_INDEX]
                identity_loss = torch.mean(identity_residual ** 2)
                loss = task_loss + identity_strength * identity_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at seed={seed}, member={member}, epoch={epoch + 1}")
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()
                if epoch in (0, 49, 99, 199, 299):
                    losses.append({
                        "epoch": epoch + 1,
                        "total_normalized_loss": float(loss.detach()),
                        "task_normalized_mse": float(task_loss.detach()),
                        "identity_normalized_mse": float(identity_loss.detach()),
                    })
            network.eval()
            models.append(network)
            state_dicts.append({name: value.detach().cpu().clone() for name, value in network.state_dict().items()})
            histories.append({"member": member, "seed": member_seed, "losses": losses})

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "seed": int(seed),
        "members": 3,
        "epochs": 300,
        "identity_strength": float(identity_strength),
        "training_case_ids": list(training_ids),
        "input_dim": int(x.shape[1]),
        "output_dim": int(y.shape[1]),
        "x_mean": torch.as_tensor(x_scaler.mean_, dtype=torch.float64),
        "x_scale": torch.as_tensor(x_scaler.scale_, dtype=torch.float64),
        "y_mean": torch.as_tensor(y_scaler.mean_, dtype=torch.float64),
        "y_scale": torch.as_tensor(y_scaler.scale_, dtype=torch.float64),
        "state_dicts": state_dicts,
        "history": histories,
    }
    x_query = torch.as_tensor(x_scaler.transform(x), dtype=torch.float64)
    with torch.no_grad():
        members = np.stack([
            network(x_query).cpu().numpy() * y_scaler.scale_ + y_scaler.mean_
            for network in models
        ])
    if not np.isfinite(members).all():
        raise FloatingPointError("Constrained model produced nonfinite fitting predictions")
    return payload, members, histories


def _replay_checkpoint(path: Path, x: np.ndarray) -> np.ndarray:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"Unexpected constrained-checkpoint schema: {path}")
    x_mean = payload["x_mean"].numpy()
    x_scale = payload["x_scale"].numpy()
    y_mean = payload["y_mean"].numpy()
    y_scale = payload["y_scale"].numpy()
    tx = torch.as_tensor((x - x_mean) / x_scale, dtype=torch.float64)
    outputs = []
    with torch.no_grad():
        for state in payload["state_dicts"]:
            model = _build_network(int(payload["input_dim"]), int(payload["output_dim"]))
            model.load_state_dict(state)
            model.eval()
            outputs.append(model(tx).cpu().numpy() * y_scale + y_mean)
    return np.stack(outputs)


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((np.asarray(prediction, float) - np.asarray(truth, float)) ** 2, axis=0))


def _metrics(
    baseline: np.ndarray,
    candidates: np.ndarray,
    truth: np.ndarray,
    groups: np.ndarray,
    target_names: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    partitions = {"All valid OOF": np.ones(len(groups), dtype=bool)}
    partitions.update({label: groups == group for group, label in PARAMETER_LABELS.items()})
    for lambda_index, strength in enumerate(LAMBDA_VALUES):
        name = f"lambda_{strength:g}"
        metrics[name] = {}
        gate_by_policy: dict[str, Any] = {}
        for policy_index, policy in enumerate(POLICIES):
            metrics[name][policy] = {}
            policy_gates: dict[str, Any] = {}
            for partition, mask in partitions.items():
                if not np.any(mask):
                    raise ValueError(f"No OOF cases for partition {partition}")
                base_rmse_by_seed = np.stack([_rmse(baseline[policy_index, seed, mask], truth[mask]) for seed in range(3)])
                candidate_rmse_by_seed = np.stack([
                    _rmse(candidates[lambda_index, policy_index, seed, mask], truth[mask])
                    for seed in range(3)
                ])
                base_identity: list[float | None] = []
                candidate_identity: list[float | None] = []
                base_nonpositive: list[int] = []
                candidate_nonpositive: list[int] = []
                for seed in range(3):
                    b = baseline[policy_index, seed, mask]
                    c = candidates[lambda_index, policy_index, seed, mask]
                    base_work_ok, candidate_work_ok = b[:, WTOTAL_INDEX] > 0, c[:, WTOTAL_INDEX] > 0
                    base_nonpositive.append(int((~base_work_ok).sum()))
                    candidate_nonpositive.append(int((~candidate_work_ok).sum()))
                    if base_work_ok.all():
                        base_identity.append(float(np.sqrt(np.mean((b[:, COP_INDEX] - b[:, QCOOL_INDEX] / b[:, WTOTAL_INDEX]) ** 2))))
                    else:
                        base_identity.append(None)
                    if candidate_work_ok.all():
                        candidate_identity.append(float(np.sqrt(np.mean((c[:, COP_INDEX] - c[:, QCOOL_INDEX] / c[:, WTOTAL_INDEX]) ** 2))))
                    else:
                        candidate_identity.append(None)
                target_rows: dict[str, Any] = {}
                for target_index in range(truth.shape[1]):
                    bvals, cvals = base_rmse_by_seed[:, target_index], candidate_rmse_by_seed[:, target_index]
                    target_rows[target_names[target_index]] = {
                        "baseline_rmse_by_seed": bvals.tolist(),
                        "candidate_rmse_by_seed": cvals.tolist(),
                        "baseline_mean_rmse": float(bvals.mean()),
                        "candidate_mean_rmse": float(cvals.mean()),
                        "mean_relative_change_fraction": float(cvals.mean() / bvals.mean() - 1.0) if bvals.mean() else None,
                    }
                metrics[name][policy][partition] = {
                    "case_count": int(mask.sum()),
                    "target_metrics": target_rows,
                    "identity_residual_rmse_by_seed": candidate_identity,
                    "baseline_identity_residual_rmse_by_seed": base_identity,
                    "nonpositive_predicted_work_by_seed": candidate_nonpositive,
                }
                if partition == "All valid OOF":
                    cop_ratios = candidate_rmse_by_seed[:, COP_INDEX] / base_rmse_by_seed[:, COP_INDEX]
                    non_cop = [index for index in FORMAL_TARGET_INDICES if index != COP_INDEX]
                    relative_non_cop = {
                        target_names[index]: float(candidate_rmse_by_seed[:, index].mean() / base_rmse_by_seed[:, index].mean() - 1.0)
                        for index in non_cop
                    }
                    gate = {
                        "cop_rmse_better_all_three_seeds": bool(np.all(cop_ratios < 1.0)),
                        "cop_rmse_better_for_at_least_two_seeds": bool(np.sum(cop_ratios < 1.0) >= 2),
                        "mean_cop_rmse_improvement_fraction": float(1.0 - candidate_rmse_by_seed[:, COP_INDEX].mean() / base_rmse_by_seed[:, COP_INDEX].mean()),
                        "all_other_formal_target_mean_rmse_regressions_at_most_5_percent": bool(all(value <= 0.05 for value in relative_non_cop.values())),
                        "other_formal_target_relative_changes": relative_non_cop,
                        "positive_predicted_work_all_seeds": bool(all(value == 0 for value in candidate_nonpositive)),
                        "all_three_seed_identity_residuals_finite": bool(all(value is not None and np.isfinite(value) for value in candidate_identity)),
                    }
                    policy_gates[policy] = gate
            gate_by_policy[policy] = policy_gates[policy]
        gates[name] = {
            "by_training_policy": gate_by_policy,
            "screen_gate_passed": bool(
                gate_by_policy
                and all(
                    record["cop_rmse_better_for_at_least_two_seeds"]
                    and record["mean_cop_rmse_improvement_fraction"] > 0
                    and record["all_other_formal_target_mean_rmse_regressions_at_most_5_percent"]
                    and record["positive_predicted_work_all_seeds"]
                    and record["all_three_seed_identity_residuals_finite"]
                    for record in gate_by_policy.values()
                )
            ),
        }
    return metrics, gates


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    fields = [
        "case_id", "parameter_group", "fold", "training_policy", "method",
        "identity_strength", "seed", "true_COP", "predicted_COP",
        "true_Qcool_J", "predicted_Qcool_J", "true_Wtotal_for_COP_J",
        "predicted_Wtotal_for_COP_J", "COP_identity_residual",
    ]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _make_rows(
    ids: list[str], groups: np.ndarray, folds: np.ndarray, truth: np.ndarray,
    baseline: np.ndarray, candidates: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    methods = [("direct_baseline", None, None)]
    methods.extend(("training_identity_penalty", idx, strength) for idx, strength in enumerate(LAMBDA_VALUES))
    for method, lambda_index, strength in methods:
        predictions = baseline if lambda_index is None else candidates[lambda_index]
        for policy_index, policy in enumerate(POLICIES):
            for seed_index, seed in enumerate(SEEDS):
                for case_index, case_id in enumerate(ids):
                    pred = predictions[policy_index, seed_index, case_index]
                    denominator = float(pred[WTOTAL_INDEX])
                    identity_residual = (
                        float(pred[COP_INDEX] - pred[QCOOL_INDEX] / denominator)
                        if denominator > 0 else ""
                    )
                    rows.append({
                        "case_id": case_id,
                        "parameter_group": PARAMETER_LABELS[int(groups[case_index])],
                        "fold": int(folds[case_index]),
                        "training_policy": policy,
                        "method": method,
                        "identity_strength": "" if strength is None else strength,
                        "seed": int(seed),
                        "true_COP": float(truth[case_index, COP_INDEX]),
                        "predicted_COP": float(pred[COP_INDEX]),
                        "true_Qcool_J": float(truth[case_index, QCOOL_INDEX]),
                        "predicted_Qcool_J": float(pred[QCOOL_INDEX]),
                        "true_Wtotal_for_COP_J": float(truth[case_index, WTOTAL_INDEX]),
                        "predicted_Wtotal_for_COP_J": denominator,
                        "COP_identity_residual": identity_residual,
                    })
    return rows


def _load_saved_baseline() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(SOURCE / "predictions.npz", allow_pickle=False) as archive:
        saved = {name: archive[name].copy() for name in archive.files}
    return saved, json.loads((SOURCE / "protocol.json").read_text(encoding="utf-8"))


def _build_protocol(data: dict[str, Any], source_protocol: dict[str, Any]) -> dict[str, Any]:
    folds = make_folds(data)
    if folds != source_protocol["folding"]["folds"]:
        raise ValueError("Reconstructed train-role folds differ from the frozen baseline protocol")
    source_hashes = {
        name: sha256_file(path).lower()
        for name, path in _source_artifacts().items()
        if name != "screen_implementation"
    }
    source_hashes["screen_implementation"] = sha256_file(Path(__file__).resolve()).lower()
    protocol = {
        "status": "prepared_before_wp2_cop_identity_loss_training",
        "schema": SCHEMA,
        "purpose": "Test a training-time consistency penalty for the exact archived identity COP = Qcool / total work.",
        "evidence_scope": {
            "source_role": "original training role only",
            "scored_cases": "29 reconciled valid-physics OOF training cases",
            "case_counts_by_parameter_group": {"Parameter 1": 25, "Parameter 2": 4},
            "validation": "same frozen four-fold split and exact baseline checkpoints as the direct-output reference",
            "calibration_cases_used": False,
            "test_cases_used": False,
            "fresh_physical_solver_calls": 0,
            "new_design_or_unseen_material_claim": False,
        },
        "sources": {
            "data": "data/scalar63.npz",
            "fixed_oof_reference": "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1",
            "source_sha256": source_hashes,
        },
        "folding": {
            "method": "reuse exact four parameter-stratified folds from the direct-output baseline",
            "folds": source_protocol["folding"]["folds"],
        },
        "model": {
            "architecture": "7 -> 32 -> 32 -> 6 MLP ensemble",
            "members": 3,
            "epochs_per_member": 300,
            "optimizer": "AdamW(lr=0.002, weight_decay=0.0001), full-batch, gradient norm clip 10",
            "seed_values": list(SEEDS),
            "output_scalers": "StandardScaler fitted on each fold/policy training subset only",
        },
        "training_policies": list(POLICIES),
        "identity_loss": {
            "equation": "standardized six-target MSE + lambda * standardized (COP_pred - Qcool_pred / softplus(Wtotal_pred))^2",
            "lambda_values": list(LAMBDA_VALUES),
            "positive_training_denominator": "softplus of the raw predicted total-work output, plus 1e-12",
            "evaluation_denominator": "unmodified raw predicted total work; nonpositive values fail the gate",
        },
        "predeclared_screen_gate": {
            "per_training_policy": [
                "mean COP RMSE improves and at least two of three seeds improve",
                "mean RMSE regression is at most 5% for each other formal WP2 target",
                "predicted total work remains positive for every scored OOF case and seed",
                "identity residual is finite for all three seeds",
            ],
            "promotion": "never automatic; this screen uses development OOF cases and cannot promote a default model",
        },
        "parameter_naming": "Use Parameter 1 and Parameter 2 in summaries and figures; preserve raw case IDs only as audit keys.",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "expected_fits": len(LAMBDA_VALUES) * len(POLICIES) * len(source_protocol["folding"]["folds"]) * len(SEEDS),
        "fresh_physical_solver_calls": 0,
    }
    return protocol


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = Path(output).resolve()
    evidence_root = (ROOT / "evidence/local_studies").resolve()
    if not output.is_relative_to(evidence_root) or output == evidence_root:
        raise ValueError("Output must be a new directory below evidence/local_studies")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing study: {output}")

    data, source_protocol, _, source_predictions = _load_source()
    protocol = _build_protocol(data, source_protocol)
    ids = sorted(data["ids"][
        (data["split"] == "train")
        & np.asarray([data["labels"][case_id] == "valid_physics_case" for case_id in data["ids"]])
    ].tolist())
    case_index = {case_id: index for index, case_id in enumerate(data["ids"])}
    scored_indices = np.asarray([case_index[case_id] for case_id in ids], dtype=int)
    groups = data["groups"][scored_indices]
    truth = data["y"][scored_indices]
    fold_for_id = {
        case_id: int(fold["fold"])
        for fold in source_protocol["folding"]["folds"]
        for case_id in fold["validation_case_ids"]
    }
    folds = np.asarray([fold_for_id[case_id] for case_id in ids], dtype=int)
    if (len(ids), int(np.sum(groups == 1)), int(np.sum(groups == 2))) != (29, 25, 4):
        raise ValueError("Frozen OOF case/group counts changed")

    source_ids = source_predictions["case_ids"].astype(str).tolist()
    if source_ids != ids:
        raise ValueError("Frozen reference case ordering differs from the registered OOF split")
    baseline = np.asarray(source_predictions["mlp_by_policy_seed"], dtype=float).copy()
    expected_baseline_shape = (len(POLICIES), len(SEEDS), len(ids), data["y"].shape[1])
    if baseline.shape != expected_baseline_shape:
        raise ValueError("Frozen baseline array has an unexpected shape")
    candidates = np.full(
        (len(LAMBDA_VALUES), len(POLICIES), len(SEEDS), len(ids), data["y"].shape[1]),
        np.nan,
        dtype=float,
    )

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    started = time.perf_counter()
    replay_count = 0
    source_checkpoint_replay_count = 0
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for fold in source_protocol["folding"]["folds"]:
            fold_number = int(fold["fold"])
            validation_ids = list(fold["validation_case_ids"])
            validation_index = row_indices(data, validation_ids)
            positions = np.asarray([ids.index(case_id) for case_id in validation_ids], dtype=int)

            for policy_index, policy in enumerate(POLICIES):
                training_ids = list(fold["policies"][policy]["training_case_ids"])
                fitting_index = row_indices(data, training_ids)
                if set(training_ids) & set(validation_ids):
                    raise ValueError(f"Training/validation leakage in fold {fold_number}, {policy}")
                if any(data["split"][case_index[case_id]] != "train" for case_id in training_ids + validation_ids):
                    raise ValueError("A fitting or validation case is outside the original training role")

                # Reproduce and verify the frozen direct model before comparing candidates.
                for seed_index, seed in enumerate(SEEDS):
                    baseline_path = SOURCE / "checkpoints" / policy / f"fold_{fold_number:02d}_seed_{seed}.pt"
                    base_model = LearningEnsemble.load(baseline_path)
                    if list(base_model.training_ids) != training_ids:
                        raise ValueError(f"Baseline checkpoint training IDs changed: {baseline_path}")
                    base_replay = base_model.predict_members(data["x"][validation_index]).mean(axis=0)
                    expected = baseline[policy_index, seed_index, positions]
                    if not np.array_equal(base_replay, expected):
                        raise ValueError(f"Direct baseline checkpoint did not replay exactly: {baseline_path}")
                    source_checkpoint_replay_count += 1

                for lambda_index, strength in enumerate(LAMBDA_VALUES):
                    for seed_index, seed in enumerate(SEEDS):
                        payload, _, history = _train_constrained(
                            data["x"][fitting_index], data["y"][fitting_index], training_ids,
                            seed=int(seed), identity_strength=float(strength),
                        )
                        payload.update({"fold": fold_number, "training_policy": policy})
                        checkpoint = (
                            output / f"lambda_{strength:g}" / policy
                            / f"fold_{fold_number:02d}_seed_{seed}.pt"
                        )
                        checkpoint.parent.mkdir(parents=True, exist_ok=True)
                        with checkpoint.open("xb") as handle:
                            torch.save(payload, handle)

                        replay = _replay_checkpoint(checkpoint, data["x"][validation_index])
                        prediction = replay.mean(axis=0)
                        candidates[lambda_index, policy_index, seed_index, positions] = prediction
                        if not np.isfinite(prediction).all():
                            raise FloatingPointError(f"Nonfinite validation prediction: {checkpoint}")
                        replay_count += 1

    finally:
        torch.set_num_threads(old_threads)

    if not np.isfinite(candidates).all():
        raise RuntimeError("At least one constrained OOF prediction was not populated")
    metrics, gates = _metrics(baseline, candidates, truth, groups, data["targets"])
    prediction_path = output / "predictions.npz"
    with prediction_path.open("xb") as handle:
        np.savez_compressed(
            handle,
            case_ids=np.asarray(ids, dtype="U96"),
            parameter_group=groups,
            fold=folds,
            truth=truth,
            baseline_predictions=baseline,
            constrained_predictions=candidates,
            lambda_values=np.asarray(LAMBDA_VALUES, dtype=float),
            policy_names=np.asarray(POLICIES, dtype="U40"),
            seeds=np.asarray(SEEDS, dtype=int),
        )
    csv_path = output / "per_case_predictions.csv"
    csv_path.write_bytes(_csv_bytes(_make_rows(ids, groups, folds, truth, baseline, candidates)))

    summary = {
        "status": "completed_wp2_cop_identity_loss_screen",
        "schema": SCHEMA,
        "model_decision": "reference model unchanged; no candidate promotion",
        "interpretation": "Internal train-role OOF development comparison only. It does not establish independent design performance, unseen-material transfer, or energy closure.",
        "case_counts": {
            "valid_oof_cases": len(ids),
            "Parameter 1": int(np.sum(groups == 1)),
            "Parameter 2": int(np.sum(groups == 2)),
        },
        "fit_count": len(LAMBDA_VALUES) * len(POLICIES) * len(SEEDS) * len(source_protocol["folding"]["folds"]),
        "baseline_checkpoint_replay_count": source_checkpoint_replay_count,
        "candidate_checkpoint_replay_count": replay_count,
        "fresh_physical_solver_calls": 0,
        "calibration_or_test_rows_used": False,
        "elapsed_seconds": float(time.perf_counter() - started),
        "metrics": metrics,
        "predeclared_gates": gates,
        "any_screen_gate_passed": bool(any(item["screen_gate_passed"] for item in gates.values())),
        "seed_spread_interpretation": "Three deterministic optimization seeds; not a confidence interval over designs.",
        "source_sha256": protocol["sources"]["source_sha256"],
        "artifacts": {
            path.relative_to(output).as_posix(): sha256_file(path)
            for path in sorted(output.rglob("*")) if path.is_file()
        },
    }
    write_json(output / "summary.json", summary)
    verification = verify(output)
    write_json(output / "verification.json", verification)
    return {
        "status": summary["status"],
        "output": output.relative_to(ROOT).as_posix(),
        "fit_count": summary["fit_count"],
        "candidate_checkpoint_replay_count": replay_count,
        "baseline_checkpoint_replay_count": source_checkpoint_replay_count,
        "fresh_physical_solver_calls": 0,
        "any_screen_gate_passed": summary["any_screen_gate_passed"],
        "elapsed_seconds": summary["elapsed_seconds"],
    }


def verify(output: Path) -> dict[str, Any]:
    output = Path(output).resolve()
    data, source_protocol, _, source_predictions = _load_source()
    protocol_path, summary_path = output / "protocol.json", output / "summary.json"
    if not protocol_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("A completed screen requires protocol.json and summary.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if protocol.get("schema") != SCHEMA or summary.get("schema") != SCHEMA:
        raise ValueError("Unexpected WP2 identity-loss screen schema")
    expected_hashes = {
        name: sha256_file(path).lower()
        for name, path in _source_artifacts().items()
        if name != "screen_implementation"
    }
    expected_hashes["screen_implementation"] = sha256_file(Path(__file__).resolve()).lower()
    if protocol["sources"]["source_sha256"] != expected_hashes:
        raise ValueError("One or more source hashes differ from the pre-run protocol")

    with np.load(output / "predictions.npz", allow_pickle=False) as archive:
        saved = {name: archive[name].copy() for name in archive.files}
    ids = saved["case_ids"].astype(str).tolist()
    expected_ids = sorted(data["ids"][
        (data["split"] == "train")
        & np.asarray([data["labels"][case_id] == "valid_physics_case" for case_id in data["ids"]])
    ].tolist())
    if ids != expected_ids or len(ids) != 29:
        raise ValueError("Saved predictions include nontraining or nonvalid cases")
    truth_ix = row_indices(data, ids)
    truth = saved["truth"]
    if not np.array_equal(truth, data["y"][truth_ix]):
        raise ValueError("Saved OOF targets differ from the source rows")
    if not np.array_equal(saved["parameter_group"], data["groups"][truth_ix]):
        raise ValueError("Saved Parameter 1/Parameter 2 assignments differ from source data")
    if saved["baseline_predictions"].shape != (2, 3, 29, 6):
        raise ValueError("Saved baseline predictions have the wrong shape")
    if saved["constrained_predictions"].shape != (2, 2, 3, 29, 6):
        raise ValueError("Saved constrained predictions have the wrong shape")
    if not np.array_equal(saved["baseline_predictions"], source_predictions["mlp_by_policy_seed"]):
        raise ValueError("The direct baseline predictions differ from frozen source OOF predictions")
    if not np.isfinite(saved["constrained_predictions"]).all():
        raise ValueError("Constrained predictions contain nonfinite values")

    fold_lookup = {
        case_id: int(fold["fold"])
        for fold in source_protocol["folding"]["folds"]
        for case_id in fold["validation_case_ids"]
    }
    folds = np.asarray([fold_lookup[case_id] for case_id in ids], dtype=int)
    if not np.array_equal(saved["fold"], folds):
        raise ValueError("Saved fold assignments differ from the fixed source split")

    exact_replays = 0
    for fold in source_protocol["folding"]["folds"]:
        fold_number = int(fold["fold"])
        validation_ids = list(fold["validation_case_ids"])
        validation_index = row_indices(data, validation_ids)
        positions = np.asarray([ids.index(case_id) for case_id in validation_ids], dtype=int)
        for policy_index, policy in enumerate(POLICIES):
            training_ids = list(fold["policies"][policy]["training_case_ids"])
            if set(training_ids) & set(validation_ids):
                raise ValueError("Training and validation IDs overlap")
            if any(data["split"][case_index] != "train" for case_id in training_ids + validation_ids
                   for case_index in [int(np.flatnonzero(data["ids"] == case_id)[0])]):
                raise ValueError("A fitting or scored case is outside the original training role")
            for lambda_index, strength in enumerate(LAMBDA_VALUES):
                for seed_index, seed in enumerate(SEEDS):
                    checkpoint = (
                        output / f"lambda_{strength:g}" / policy
                        / f"fold_{fold_number:02d}_seed_{seed}.pt"
                    )
                    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    if payload.get("training_case_ids") != training_ids:
                        raise ValueError(f"Candidate checkpoint uses different training IDs: {checkpoint}")
                    if float(payload.get("identity_strength", -1)) != float(strength):
                        raise ValueError(f"Candidate checkpoint has the wrong penalty strength: {checkpoint}")
                    replay = _replay_checkpoint(checkpoint, data["x"][validation_index]).mean(axis=0)
                    if not np.array_equal(replay, saved["constrained_predictions"][lambda_index, policy_index, seed_index, positions]):
                        raise ValueError(f"Candidate checkpoint replay mismatch: {checkpoint}")
                    exact_replays += 1

    groups = saved["parameter_group"]
    metrics, gates = _metrics(
        saved["baseline_predictions"], saved["constrained_predictions"], truth, groups, data["targets"]
    )
    if metrics != summary["metrics"] or gates != summary["predeclared_gates"]:
        raise ValueError("Metrics or gate outcomes do not recompute from saved OOF predictions")
    for relative_path, expected_hash in summary["artifacts"].items():
        artifact = output / Path(relative_path)
        if not artifact.is_file() or sha256_file(artifact).lower() != str(expected_hash).lower():
            raise ValueError(f"Evidence artifact hash mismatch: {relative_path}")
    expected_rows = 29 * 3 * 2 * 3
    with (output / "per_case_predictions.csv").open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    if len(csv_rows) != expected_rows:
        raise ValueError(f"Per-case CSV has {len(csv_rows)} rows; expected {expected_rows}")
    if any(row["parameter_group"] not in PARAMETER_LABELS.values() for row in csv_rows):
        raise ValueError("Per-case report uses a nonstandard parameter-group label")

    return {
        "status": "verified_wp2_cop_identity_loss_screen",
        "source_hashes_match": True,
        "training_role_and_validity_boundary_verified": True,
        "valid_oof_case_count": len(ids),
        "parameter_group_labels_verified": ["Parameter 1", "Parameter 2"],
        "baseline_oof_exactly_matches_frozen_source": True,
        "candidate_checkpoint_replay_count": exact_replays,
        "candidate_checkpoints_replay_exactly": exact_replays == 48,
        "metrics_and_gates_recomputed": True,
        "per_case_csv_row_count": len(csv_rows),
        "calibration_or_test_rows_used": False,
        "fresh_physical_solver_calls": 0,
        "verification_scope": "Data/split containment, deterministic replay, metric reconstruction and report-label integrity; no independent-design inference.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="Create an evidence folder; existing paths are refused.")
    group.add_argument("--verify", type=Path, help="Verify a completed screen without training.")
    args = parser.parse_args()
    result = run(args.output) if args.output else verify(args.verify)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

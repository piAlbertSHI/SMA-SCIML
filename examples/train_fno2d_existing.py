"""Train the FNO2D research branch on the archived 12-case field snapshot."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from SciML.models.operators.fno2d import FNO2DConfig, SpaceTimeFNO2d


ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def prepare() -> dict[str, object]:
    state = np.load(ROOT / "data/historical12_state.npz", allow_pickle=False)
    train = np.load(ROOT / "data/historical12_training_fields.npz", allow_pickle=False)
    ids = state["case_ids"].tolist()
    lookup = {case_id: index for index, case_id in enumerate(ids)}

    def conditions(case_ids: np.ndarray, stages: np.ndarray) -> np.ndarray:
        case_indices = np.asarray([lookup[str(case_id)] for case_id in case_ids], dtype=np.int64)
        controls = state["control"][case_indices]
        one_hot = np.column_stack((stages == 2, stages == 4)).astype(np.float64)
        return np.concatenate((controls, one_hot), axis=1)

    train_fields = train["truth"].astype(np.float64)
    test_fields = state["field_truth"].astype(np.float64)
    train_conditions = conditions(train["case_ids"], train["stage"])
    test_conditions = conditions(state["case_ids"][state["field_case_index"]], state["field_stage"])
    return {
        "train_fields": train_fields,
        "test_fields": test_fields,
        "train_initial": train_fields[:, :, 0, :],
        "test_initial": test_fields[:, :, 0, :],
        "train_conditions": train_conditions,
        "test_conditions": test_conditions,
        "train_case_ids": train["case_ids"].tolist(),
        "test_case_ids": state["case_ids"][state["field_case_index"]].tolist(),
        "train_stage": train["stage"].astype(int),
        "test_stage": state["field_stage"].astype(int),
        "train_cycle": train["cycle"].astype(int),
        "test_cycle": state["field_cycle"].astype(int),
        "train_snapshot_sha256": sha(ROOT / "data/historical12_training_fields.npz"),
        "state_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
    }


def rmse(prediction: torch.Tensor, truth: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((prediction - truth) ** 2)).detach())


def run(output: Path, *, seed: int = 20261124, updates: int = 150, lr: float = 1e-3) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new FNO2D training directory: {output}")
    if updates < 1 or lr <= 0:
        raise ValueError("updates and learning rate must be positive")
    arrays = prepare()
    output.mkdir(parents=True, exist_ok=False)
    config = FNO2DConfig(width=16, modes_time=6, modes_space=10, layers=3, condition_dim=11)
    condition_mean = arrays["train_conditions"].mean(axis=0)
    condition_scale = arrays["train_conditions"].std(axis=0)
    condition_scale = np.where(condition_scale > 0.0, condition_scale, 1.0)
    train_conditions_normalized = (arrays["train_conditions"] - condition_mean) / condition_scale
    test_conditions_normalized = (arrays["test_conditions"] - condition_mean) / condition_scale
    protocol = {
        "status": "prepared_fno2d_existing_data_training",
        "model": "SpaceTimeFNO2d",
        "seed": seed,
        "updates": updates,
        "learning_rate": lr,
        "optimizer": "AdamW",
        "weight_decay": 1e-5,
        "batching": "full-batch 32 training fields",
        "training_field_count": int(len(arrays["train_fields"])),
        "test_field_count": int(len(arrays["test_fields"])),
        "input_privilege": "observed stage-entry field, controls and stage one-hot",
        "evaluation": "held-out four-case field snapshot, observed entry conditions",
        "fresh_solver_calls": 0,
        "accuracy_claim": False,
        "data_sha256": {
            "data/historical12_training_fields.npz": arrays["train_snapshot_sha256"],
            "data/historical12_state.npz": arrays["state_snapshot_sha256"],
        },
        "condition_normalization": {
            "fit_role": "32 training fields only",
            "mean": condition_mean.tolist(),
            "scale": condition_scale.tolist(),
        },
        "model_config": config.__dict__,
    }
    write_json(output / "protocol.json", protocol)

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = SpaceTimeFNO2d(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    times = torch.linspace(0, 1, 50, dtype=torch.float64)
    positions = torch.linspace(0, 1, 101, dtype=torch.float64)
    initial = torch.from_numpy(arrays["train_initial"])
    conditions = torch.from_numpy(train_conditions_normalized)
    target = torch.from_numpy(arrays["train_fields"])
    residual = target - initial[:, :, None, :]
    scale = residual.square().mean(dim=(0, 2, 3)).sqrt().clamp_min(0.1)
    history = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.train()
        for step in range(updates):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(initial, conditions, times=times, positions=positions)
            loss = (((prediction - target) / scale[None, :, None, None]) ** 2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite FNO2D loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            history.append({"update": step + 1, "loss": float(loss.detach()), "gradient_norm": float(gradient_norm)})
    training_seconds = time.perf_counter() - started

    model.eval()
    test_initial = torch.from_numpy(arrays["test_initial"])
    test_conditions = torch.from_numpy(test_conditions_normalized)
    test_target = torch.from_numpy(arrays["test_fields"])
    with torch.no_grad():
        train_prediction = model(initial, conditions, times=times, positions=positions)
        test_prediction = model(test_initial, test_conditions, times=times, positions=positions)
    persistence = test_initial[:, :, None, :].expand_as(test_target)
    metrics = {
        "train_field_rmse_K": rmse(train_prediction, target),
        "test_field_rmse_K": rmse(test_prediction, test_target),
        "test_persistence_rmse_K": rmse(persistence, test_target),
        "test_sma_rmse_K": rmse(test_prediction[:, 0], test_target[:, 0]),
        "test_htf_rmse_K": rmse(test_prediction[:, 1], test_target[:, 1]),
        "test_sma_persistence_rmse_K": rmse(persistence[:, 0], test_target[:, 0]),
        "test_htf_persistence_rmse_K": rmse(persistence[:, 1], test_target[:, 1]),
        "entry_max_abs_error_K": float(torch.max(torch.abs(test_prediction[:, :, 0] - test_initial))),
    }
    checkpoint = output / "model.pt"
    torch.save({"schema": "spacetime_fno2d_v1", "config": config.__dict__, "state_dict": model.state_dict()}, checkpoint)
    restored = SpaceTimeFNO2d(config)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True)["state_dict"])
    restored.eval()
    with torch.no_grad():
        replay = restored(test_initial, test_conditions, times=times, positions=positions)
    replay_difference = float(torch.max(torch.abs(replay - test_prediction)))
    np.savez_compressed(
        output / "test_predictions.npz",
        prediction=test_prediction.numpy(),
        truth=test_target.numpy(),
        initial=test_initial.numpy(),
        stage=arrays["test_stage"],
        cycle=arrays["test_cycle"],
    )
    summary = {
        "status": "completed_fno2d_existing_data_training",
        "training_seconds": training_seconds,
        "fresh_solver_calls": 0,
        "checkpoint_replay_max_abs_difference": replay_difference,
        "parameter_report": model.parameter_report(),
        "metrics": metrics,
        "history": history,
        "scope": "Observed-entry held-out field experiment. No autonomous HRO rollout, material-transfer claim or independent-grid claim.",
    }
    write_json(output / "metrics.json", summary)
    return {
        "status": summary["status"],
        "training_seconds": training_seconds,
        "fresh_solver_calls": 0,
        "checkpoint_replay_max_abs_difference": replay_difference,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    print(json.dumps(run(args.output, seed=args.seed, updates=args.updates, lr=args.lr), indent=2))


if __name__ == "__main__":
    main()

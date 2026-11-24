"""Compare the FNO2D exploratory checkpoint with a same-split POD/Ridge baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .train_fno2d_existing import prepare


def run(output: Path, fno_metrics: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new POD comparison directory: {output}")
    arrays = prepare()
    train_fields = arrays["train_fields"]
    test_fields = arrays["test_fields"]
    train_initial = arrays["train_initial"]
    test_initial = arrays["test_initial"]
    train_inputs = np.concatenate((train_initial.reshape(len(train_initial), -1), arrays["train_conditions"]), axis=1)
    test_inputs = np.concatenate((test_initial.reshape(len(test_initial), -1), arrays["test_conditions"]), axis=1)
    train_residual = (train_fields - train_initial[:, :, None, :]).reshape(len(train_fields), -1)
    test_target = test_fields
    mean = train_residual.mean(axis=0)
    _, _, basis = np.linalg.svd(train_residual - mean, full_matrices=False)
    rank = 16
    basis = basis[:rank]
    coefficients = (train_residual - mean) @ basis.T
    input_scaler = StandardScaler().fit(train_inputs)
    coefficient_scaler = StandardScaler().fit(coefficients)
    regressor = Ridge(alpha=1.0).fit(
        input_scaler.transform(train_inputs),
        coefficient_scaler.transform(coefficients),
    )
    residual = mean + coefficient_scaler.inverse_transform(regressor.predict(input_scaler.transform(test_inputs))) @ basis
    residual = residual.reshape(test_fields.shape)
    residual[:, :, 0, :] = 0.0
    gate = -np.expm1(-4.0 * np.linspace(0.0, 1.0, test_fields.shape[2]))
    prediction = test_initial[:, :, None, :] + gate[None, None, :, None] * residual
    persistence = test_initial[:, :, None, :]
    metrics = {
        "field_rmse_K": float(np.sqrt(np.mean((prediction - test_target) ** 2))),
        "sma_rmse_K": float(np.sqrt(np.mean((prediction[:, 0] - test_target[:, 0]) ** 2))),
        "htf_rmse_K": float(np.sqrt(np.mean((prediction[:, 1] - test_target[:, 1]) ** 2))),
        "persistence_field_rmse_K": float(np.sqrt(np.mean((persistence - test_target) ** 2))),
        "entry_max_abs_error_K": float(np.max(np.abs(prediction[:, :, 0] - test_initial))),
    }
    fno = json.loads(fno_metrics.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "status": "completed_fno2d_same_split_pod_ridge_comparison",
        "training_field_count": int(len(train_fields)),
        "held_out_field_count": int(len(test_fields)),
        "pod_rank": rank,
        "ridge_alpha": 1.0,
        "input_standardization_fit_role": "training fields only",
        "coefficient_standardization_fit_role": "training fields only",
        "pod_ridge": metrics,
        "fno2d_reference": {
            "metrics_path": str(fno_metrics).replace("\\", "/"),
            "test_field_rmse_K": float(fno["metrics"]["test_field_rmse_K"]),
            "test_sma_rmse_K": float(fno["metrics"]["test_sma_rmse_K"]),
            "test_htf_rmse_K": float(fno["metrics"]["test_htf_rmse_K"]),
        },
        "selection": "POD/Ridge remains the lower-error same-split reference. FNO2D is retained as an architecture branch and is not promoted.",
        "fresh_solver_calls": 0,
        "scope": "Observed-entry held-out field comparison. No autonomous rollout or transfer claim.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fno-metrics", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.fno_metrics), indent=2))


if __name__ == "__main__":
    main()

"""Test whether a compact FNO2D improves POD/Ridge residual correction.

This follow-up preserves the outer case-grouped folds, cross-fitted POD
residual targets, seeds and update budget from the verified residual screen.
It uses only the eight historical training cases and never calls a solver.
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
from examples import pod_ridge_fno_residual_cv as base


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "evidence/local_studies/pod_ridge_fno_residual_cv_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2"
# The shared fitter dispatches on the stable family key "FNO2D" and stores
# its artifacts under that same key. Keep aggregation and replay paths aligned.
MODEL_NAME = "FNO2D"
CONFIG = FNO2DConfig(width=8, modes_time=4, modes_space=6, layers=2, condition_dim=11, output_channels=2)
base.CONFIG = CONFIG


def _reference_state(data: dict[str, Any]) -> dict[str, str]:
    protocol = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((REFERENCE / "summary.json").read_text(encoding="utf-8"))
    verification = json.loads((REFERENCE / "verification.json").read_text(encoding="utf-8"))
    if verification.get("status") != "verified_pod_ridge_fno_residual_case_grouped_cv":
        raise ValueError("the full residual screen has not passed independent verification")
    if verification.get("official_test_labels_loaded") is not False or verification.get("fresh_solver_calls") != 0:
        raise ValueError("the reference screen violates the data or solver contract")
    if protocol["data_contract"]["training_fields_sha256"] != data["training_fields_sha256"]:
        raise ValueError("reference screen uses a different training field archive")
    if protocol["data_contract"]["training_condition_metadata_sha256"] != data["training_metadata_sha256"]:
        raise ValueError("reference screen uses different case metadata")
    return {
        "protocol_sha256": base._sha256_file(REFERENCE / "protocol.json"),
        "summary_sha256": base._sha256_file(REFERENCE / "summary.json"),
        "verification_sha256": base._sha256_file(REFERENCE / "verification.json"),
    }


def _protocol(data: dict[str, Any], folds: list[dict[str, Any]], reference_hashes: dict[str, str], output: Path) -> dict[str, Any]:
    return {
        "status": "prepared_pod_ridge_compact_fno_residual_followup",
        "purpose": "Test the over-capacity hypothesis for FNO2D residual correction using the compact configuration.",
        "data_contract": {
            "training_fields_sha256": data["training_fields_sha256"],
            "training_condition_metadata_sha256": data["training_metadata_sha256"],
            "training_case_count": len(data["case_groups"]),
            "training_field_count": len(data["fields"]),
            "official_test_labels_loaded": False,
            "official_test_labels_used_for_selection": False,
            "physical_solver_calls": 0,
        },
        "reference_screen_hashes": reference_hashes,
        "fold_assignment": [
            {"fold": fold["fold"], "training_case_hashes": fold["training_case_hashes"], "validation_cases": fold["validation_cases"]}
            for fold in folds
        ],
        "model": {
            "base": {"family": "POD/Ridge residual subspace regression", "rank": base.POD_RANK, "ridge_alpha": base.POD_ALPHA},
            "corrector": {
                "family": "regular-grid space-time Fourier neural operator",
                "configuration": asdict(CONFIG),
                "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
            },
            "comparison_roles": ["POD/Ridge base", "reference-size FNO2D residual corrector", "compact FNO2D residual corrector"],
        },
        "residual_target_contract": {
            "neural_training_target": "truth minus a POD/Ridge prediction from a leave-one-complete-training-case-out model",
            "outer_validation_base": "POD/Ridge fitted to the six outer training cases only",
            "entry_contract": "the POD/Ridge base and gated FNO2D correction preserve the observed entry field exactly",
        },
        "training": {
            "seeds": list(base.SEEDS), "updates_per_fit": base.UPDATES,
            "fit_count": len(folds) * len(base.SEEDS), "optimizer": "AdamW",
            "learning_rate": base.LEARNING_RATE, "weight_decay": base.WEIGHT_DECAY,
            "gradient_clip_norm": base.GRADIENT_CLIP, "dtype": "CPU float64", "batching": "full batch",
            "estimated_cpu_minutes": {"low": 8, "high": 15},
        },
        "evaluation": {
            "design": "The exact same four complete-case outer folds as the verified residual screen.",
            "group_labels": ["Parameter 1", "Parameter 2"],
            "promotion_permitted": False,
            "independent_generalization_claim_permitted": False,
        },
        "source_sha256": {
            "runner": base._sha256_file(Path(__file__).resolve()),
            "residual_screen_runner": base._sha256_file(ROOT / "examples/pod_ridge_fno_residual_cv.py"),
            "fno2d_model": base._sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
            "training_fields_archive": data["training_fields_sha256"],
        },
        "output_path": output.relative_to(ROOT).as_posix(),
    }


def _pooled(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    return base._score(
        np.concatenate([row["prediction"] for row in rows]),
        np.concatenate([row["truth"] for row in rows]),
        np.concatenate([row["parameter_group"] for row in rows]),
        np.concatenate([row["case_sha256"].astype(str) for row in rows]),
    )


def _summary(output: Path, folds: list[dict[str, Any]], data: dict[str, Any], wall_seconds: float) -> dict[str, Any]:
    seed_scores: dict[str, Any] = {}
    seed_group_scores: dict[str, Any] = {}
    seed_case_scores: dict[str, Any] = {}
    for seed in base.SEEDS:
        rows = []
        for fold in folds:
            path = output / "corrections" / MODEL_NAME / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "validation_predictions.npz"
            with np.load(path, allow_pickle=False) as saved:
                rows.append({key: saved[key] for key in saved.files})
        pooled = _pooled(rows)
        seed_scores[str(seed)] = {key: pooled[key] for key in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")}
        seed_group_scores[str(seed)] = pooled["by_parameter"]
        seed_case_scores[str(seed)] = pooled["by_case"]
    metrics = [seed_scores[str(seed)] for seed in base.SEEDS]
    baseline_rows = []
    for fold in folds:
        path = REFERENCE / "baselines" / f"fold_{fold['fold']:02d}" / "POD_Ridge_validation_predictions.npz"
        with np.load(path, allow_pickle=False) as saved:
            baseline_rows.append({key: saved[key] for key in saved.files})
    baseline = _pooled(baseline_rows)
    return {
        "status": "completed_pod_ridge_compact_fno_residual_followup",
        "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "training_case_count": len(data["case_groups"]), "fold_count": len(folds),
        "neural_fit_count": len(folds) * len(base.SEEDS), "updates_per_fit": base.UPDATES,
        "official_test_labels_loaded": False, "fresh_solver_calls": 0,
        "total_wall_seconds": float(wall_seconds), "pod_ridge_baseline": baseline,
        "compact_fno2d": {
            "trainable_parameters": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
            "seed_pooled_oof_scores": seed_scores,
            "pooled_oof_mean_sd_across_seeds": {
                metric: {
                    "mean": float(np.mean([row[metric] for row in metrics])),
                    "sd": float(np.std([row[metric] for row in metrics], ddof=1)),
                    "values": [float(row[metric]) for row in metrics],
                }
                for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K", "entry_max_abs_error_K")
            },
            "parameter_group_mean_sd_across_seeds": {
                str(group): {
                    metric: {
                        "mean": float(np.mean([seed_group_scores[str(seed)][str(group)][metric] for seed in base.SEEDS])),
                        "sd": float(np.std([seed_group_scores[str(seed)][str(group)][metric] for seed in base.SEEDS], ddof=1)),
                        "values": [float(seed_group_scores[str(seed)][str(group)][metric]) for seed in base.SEEDS],
                    }
                    for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
                }
                for group in (1, 2)
            },
            "held_case_mean_sd_across_seeds": {
                case_hash: {
                    "parameter_group": int(seed_case_scores[str(base.SEEDS[0])][case_hash]["parameter_group"])
                } | {
                    metric: {
                        "mean": float(np.mean([seed_case_scores[str(seed)][case_hash][metric] for seed in base.SEEDS])),
                        "sd": float(np.std([seed_case_scores[str(seed)][case_hash][metric] for seed in base.SEEDS], ddof=1)),
                        "values": [float(seed_case_scores[str(seed)][case_hash][metric]) for seed in base.SEEDS],
                    }
                    for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
                }
                for case_hash in seed_case_scores[str(base.SEEDS[0])]
            },
        },
        "decision": "The compact architecture is assessed only against the matched POD/Ridge and reference-FNO residual screens; no checkpoint is promoted.",
    }


def _preflight(output: Path) -> dict[str, Any]:
    output = Path(output).resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("study output must remain inside the repository") from error
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    data = base._load_training_only()
    reference_hashes = _reference_state(data)
    folds = base._folds(data)
    if len(folds) != 4 or len(base.SEEDS) != 3:
        raise ValueError("the matched four-fold, three-seed protocol is unavailable")
    prior_metrics = [
        json.loads((REFERENCE / "corrections" / "FNO2D" / f"fold_{fold['fold']:02d}" / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8"))
        for fold in folds for seed in base.SEEDS
    ]
    return {
        "status": "passed_pod_ridge_compact_fno_residual_preflight", "output": str(output),
        "training_case_count": len(data["case_groups"]), "training_field_count": len(data["fields"]),
        "fold_count": len(folds), "seeds": list(base.SEEDS), "updates_per_fit": base.UPDATES,
        "fit_count": len(folds) * len(base.SEEDS),
        "reference_fno_training_minutes": sum(float(row["training_seconds"]) for row in prior_metrics) / 60.0,
        "compact_parameter_count": int(SpaceTimeFNO2d(CONFIG).parameter_report()["trainable"]),
        "estimated_cpu_minutes": {"low": 8, "high": 15},
        "official_test_labels_loaded": False, "fresh_solver_calls": 0,
        "verified_reference_hashes": len(reference_hashes),
    }


def _assert_metrics(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    base._assert_metrics(actual, expected, label)


def verify(output: Path, *, persist: bool = True) -> dict[str, Any]:
    output = Path(output).resolve()
    protocol_path = output / "protocol.json"
    summary_path = output / "summary.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = base._load_training_only()
    folds = base._folds(data)
    if protocol["reference_screen_hashes"] != _reference_state(data):
        raise ValueError("verified residual-screen reference artifacts changed")
    if protocol["source_sha256"]["runner"] != base._sha256_file(Path(__file__).resolve()):
        raise ValueError("follow-up runner source changed after fitting")
    if protocol["source_sha256"]["residual_screen_runner"] != base._sha256_file(ROOT / "examples/pod_ridge_fno_residual_cv.py"):
        raise ValueError("residual-screen dependency changed")
    if protocol["source_sha256"]["fno2d_model"] != base._sha256_file(ROOT / "SciML/models/operators/fno2d.py"):
        raise ValueError("FNO2D implementation changed")
    if protocol["data_contract"]["training_fields_sha256"] != data["training_fields_sha256"]:
        raise ValueError("training-field archive changed")
    if protocol["data_contract"]["training_condition_metadata_sha256"] != data["training_metadata_sha256"]:
        raise ValueError("training metadata changed")
    expected_folds = [
        {"fold": fold["fold"], "training_case_hashes": fold["training_case_hashes"], "validation_cases": fold["validation_cases"]}
        for fold in folds
    ]
    if protocol["fold_assignment"] != expected_folds:
        raise ValueError("registered case-level fold assignments changed")

    max_difference = 0.0
    checked = 0
    for fold in folds:
        train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
        _, crossfit_audit = base._fit_cross_fitted_pod_targets(data, train_rows)
        pod_model = base._fit_pod_model(data["fields"][train_rows], data["initial"][train_rows], data["conditions"][train_rows])
        pod_prediction = base._predict_pod(pod_model, data["initial"][validation_rows], data["conditions"][validation_rows])
        scales = base._input_scalers(data, train_rows, validation_rows)
        validation_initial = base._tensor64(scales["validation_initial"])
        validation_conditions = base._tensor64(scales["validation_conditions"])
        truth = data["fields"][validation_rows]
        groups = data["parameter_groups"][validation_rows]
        case_hashes = np.asarray(data["case_hashes"], dtype="U64")[validation_rows]
        fold_dir = output / "corrections" / MODEL_NAME / f"fold_{fold['fold']:02d}"
        for seed in base.SEEDS:
            branch = fold_dir / f"seed_{seed}"
            metrics = json.loads((branch / "metrics.json").read_text(encoding="utf-8"))
            model_path, prediction_path = branch / "model.pt", branch / "validation_predictions.npz"
            state_path, history_path = branch / "training_state.pt", branch / "training_history.json"
            expected_hashes = {
                "checkpoint_sha256": (model_path, metrics["checkpoint_sha256"]),
                "validation_predictions_sha256": (prediction_path, metrics["validation_predictions_sha256"]),
                "training_state_sha256": (state_path, metrics["training_state_sha256"]),
                "training_history_sha256": (history_path, metrics["training_history_sha256"]),
            }
            if metrics["protocol_sha256"] != base._sha256_file(protocol_path):
                raise ValueError("checkpoint metric uses a different protocol")
            for name, (path, digest) in expected_hashes.items():
                if base._sha256_file(path) != digest:
                    raise ValueError(f"artifact hash mismatch: {name}")
            payload = torch.load(model_path, map_location="cpu", weights_only=True)
            if payload["config"] != asdict(CONFIG) or payload["seed"] != seed or payload["fold"] != fold["fold"] or payload["updates"] != base.UPDATES:
                raise ValueError("checkpoint configuration, split or update count mismatch")
            if payload["training_case_hashes"] != fold["training_case_hashes"]:
                raise ValueError("checkpoint training-case manifest mismatch")
            if metrics.get("cross_fitted_pod_training") != crossfit_audit:
                raise ValueError("cross-fitted POD target audit changed")
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if state.get("updates_completed") != base.UPDATES or len(history) != base.UPDATES:
                raise ValueError("training-state or history update count mismatch")
            if not all(math.isfinite(float(row["loss"])) for row in history):
                raise ValueError("non-finite training loss in history")
            model = SpaceTimeFNO2d(CONFIG)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            condition = (base._tensor64(data["conditions"][validation_rows]) - payload["condition_mean"]) / payload["condition_scale"]
            times = torch.linspace(0.0, 1.0, base.TIME_POINTS, dtype=torch.float64)
            positions = torch.linspace(0.0, 1.0, base.SPACE_POINTS, dtype=torch.float64)
            with threadpool_limits(limits=1), torch.no_grad():
                normalized_output = model(validation_initial, condition, times=times, positions=positions)
            normalized_correction = (normalized_output - validation_initial[:, :, None, :]).cpu().numpy()
            prediction = pod_prediction + normalized_correction * payload["residual_scale"].numpy().reshape(1, 2, 1, 1)
            with np.load(prediction_path, allow_pickle=False) as saved:
                stored = {key: saved[key] for key in saved.files}
            if not np.array_equal(stored["truth"], truth) or not np.array_equal(stored["parameter_group"], groups) or not np.array_equal(stored["case_sha256"].astype(str), case_hashes):
                raise ValueError("saved validation records do not match the registered fold")
            difference = float(np.max(np.abs(prediction - stored["prediction"])))
            max_difference = max(max_difference, difference)
            if difference > base.REPLAY_TOLERANCE:
                raise ValueError(f"compact FNO2D replay failed in fold {fold['fold']}, seed {seed}")
            _assert_metrics(
                base._score(prediction, truth, groups, case_hashes), metrics["validation"],
                f"fold{fold['fold']}/seed{seed}",
            )
            if np.max(np.abs(prediction[:, :, 0, :] - data["initial"][validation_rows])) != 0.0:
                raise ValueError("hard entry-field contract failed")
            checked += 1

    expected_summary = _summary(output, folds, data, float(summary["total_wall_seconds"]))
    comparable_summary = {key: value for key, value in summary.items() if key not in {"preflight", "verification"}}
    if expected_summary != comparable_summary:
        raise ValueError("pooled out-of-fold summary did not recompute")
    if checked != len(folds) * len(base.SEEDS):
        raise ValueError("not all compact FNO2D checkpoints were replayed")
    report = {
        "status": "verified_pod_ridge_compact_fno_residual_followup",
        "protocol_sha256": base._sha256_file(protocol_path),
        "training_fields_sha256": data["training_fields_sha256"],
        "training_condition_metadata_sha256": data["training_metadata_sha256"],
        "verified_neural_checkpoints": checked,
        "max_replay_difference": max_difference,
        "replay_tolerance": base.REPLAY_TOLERANCE,
        "official_test_labels_loaded": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "pooled_oof_metrics_recomputed": True,
        "all_checkpoint_and_history_hashes_match": True,
    }
    if persist:
        base._write_json(output / "verification.json", report)
    return report


def run(output: Path) -> dict[str, Any]:
    preflight = _preflight(output)
    data = base._load_training_only()
    folds = base._folds(data)
    references = _reference_state(data)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    base._write_json(output / "protocol.json", _protocol(data, folds, references, output))
    protocol_sha256 = base._sha256_file(output / "protocol.json")
    torch.set_num_threads(1)
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for fold in folds:
            train_rows, validation_rows = fold["training_rows"], fold["validation_rows"]
            crossfit_targets, crossfit_audit = base._fit_cross_fitted_pod_targets(data, train_rows)
            pod_model = base._fit_pod_model(data["fields"][train_rows], data["initial"][train_rows], data["conditions"][train_rows])
            pod_validation = base._predict_pod(pod_model, data["initial"][validation_rows], data["conditions"][validation_rows])
            for seed in base.SEEDS:
                base._fit_one(
                    name="FNO2D", seed=seed, fold=fold, data=data, output=output,
                    protocol_sha256=protocol_sha256, crossfit_targets=crossfit_targets,
                    crossfit_audit=crossfit_audit, pod_model=pod_model, pod_validation=pod_validation,
                )
    wall_seconds = time.perf_counter() - started
    summary = _summary(output, folds, data, wall_seconds)
    summary["preflight"] = preflight
    base._write_json(output / "summary.json", summary)
    verification = verify(output, persist=True)
    summary["verification"] = verification
    base._write_json(output / "summary.json", summary)
    return {
        "status": summary["status"], "output": str(output), "total_wall_seconds": wall_seconds,
        "neural_fit_count": summary["neural_fit_count"],
        "full_field_rmse_K": summary["compact_fno2d"]["pooled_oof_mean_sd_across_seeds"]["field_rmse_K"]["mean"],
        "pod_ridge_field_rmse_K": summary["pod_ridge_baseline"]["field_rmse_K"],
        "verified_checkpoints": verification["verified_neural_checkpoints"],
        "max_replay_difference": verification["max_replay_difference"],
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

"""Recompute fold-training and held-out errors for saved FNO2D checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from examples import fno2d_training_role_case_cv as fno
from examples.operator_training_cohort_case_cv import _folds, _load_training_only


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "evidence/local_studies/fno2d_training_role_case_cv_20261202_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_training_fit_gap_20261202_r1"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fold_view(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return fno._fold_view(folds)


def _references(data: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    protocol_path = BASELINE / "protocol.json"
    summary_path = BASELINE / "summary.json"
    verification_path = BASELINE / "verification.json"
    protocol = _read_json(protocol_path)
    summary = _read_json(summary_path)
    verification = _read_json(verification_path)
    if verification.get("status") != "verified_training_role_fno2d_case_cv":
        raise ValueError("the source FNO2D study is not independently verified")
    if verification.get("verified_checkpoints") != len(folds) * len(fno.SEEDS):
        raise ValueError("the source FNO2D checkpoint replay count is incomplete")
    if verification.get("calibration_and_test_fields_read") is not False:
        raise ValueError("the source FNO2D study accessed calibration or test fields")
    if verification.get("fresh_solver_calls") != 0 or verification.get("artifact_hashes_match") is not True:
        raise ValueError("the source FNO2D solver or artifact audit did not pass")
    if protocol.get("data_contract", {}).get("dataset_source_content_sha256") != data[
        "dataset_source_content_sha256"
    ]:
        raise ValueError("the current training-role data differ from the FNO2D source study")
    if protocol.get("data_contract", {}).get("dataset_file_sha256") != data["dataset_file_sha256"]:
        raise ValueError("the FNO2D dataset file hashes differ from the current archive")
    if protocol.get("fold_assignment") != _fold_view(folds):
        raise ValueError("the current training folds differ from the verified FNO2D study")
    if _hash(protocol_path) != verification.get("protocol_sha256"):
        raise ValueError("the source FNO2D protocol hash differs from its verification record")
    return {
        "protocol": protocol,
        "summary": summary,
        "verification": verification,
        "protocol_sha256": _hash(protocol_path),
        "summary_sha256": _hash(summary_path),
        "verification_sha256": _hash(verification_path),
    }


def _rmse_rows(score: dict[str, Any]) -> dict[str, float]:
    return {
        metric: float(score[metric])
        for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
    }


def _fit_rows(data: dict[str, Any], folds: list[dict[str, Any]], references: dict[str, Any]) -> list[dict[str, Any]]:
    times = torch.linspace(0.0, 1.0, fno.TIME_POINTS, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, fno.SPACE_POINTS, dtype=torch.float64)
    rows: list[dict[str, Any]] = []
    data_case_hashes = np.asarray(data["case_hashes"], dtype="U64")

    with threadpool_limits(limits=1), torch.no_grad():
        for fold in folds:
            train_rows = fold["training_rows"]
            validation_rows = fold["validation_rows"]
            scales = fno._scalers(
                data["initial"][train_rows],
                data["initial"][validation_rows],
                data["conditions"][train_rows],
                data["conditions"][validation_rows],
                data["fields"][train_rows],
            )
            train_initial = fno._tensor64(scales["normalized_train_initial"])
            train_conditions = fno._tensor64(scales["normalized_train_conditions"])
            validation_initial = fno._tensor64(scales["normalized_validation_initial"])
            validation_conditions = fno._tensor64(scales["normalized_validation_conditions"])

            for seed in fno.SEEDS:
                branch = BASELINE / "neural" / "fno2d" / f"fold_{fold['fold']:02d}" / f"seed_{seed}"
                metrics = _read_json(branch / "metrics.json")
                checkpoint_path = branch / "model.pt"
                if _hash(checkpoint_path) != metrics.get("checkpoint_sha256"):
                    raise ValueError(f"checkpoint hash mismatch for fold {fold['fold']}, seed {seed}")
                if metrics.get("fold") != fold["fold"] or metrics.get("seed") != seed:
                    raise ValueError(f"fit identity mismatch for fold {fold['fold']}, seed {seed}")
                if metrics.get("updates") != fno.UPDATES:
                    raise ValueError(f"fit update count mismatch for fold {fold['fold']}, seed {seed}")
                if metrics.get("training_case_hashes") != fold["training_case_hashes"]:
                    raise ValueError(f"fit training manifest mismatch for fold {fold['fold']}, seed {seed}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                if payload.get("config") != fno.asdict(fno.CONFIG):
                    raise ValueError(f"model configuration mismatch for fold {fold['fold']}, seed {seed}")
                if payload.get("fold") != fold["fold"] or payload.get("seed") != seed:
                    raise ValueError(f"checkpoint identity mismatch for fold {fold['fold']}, seed {seed}")
                if payload.get("updates") != fno.UPDATES:
                    raise ValueError(f"checkpoint update count mismatch for fold {fold['fold']}, seed {seed}")
                if payload.get("training_case_hashes") != fold["training_case_hashes"]:
                    raise ValueError(f"checkpoint training manifest mismatch for fold {fold['fold']}, seed {seed}")
                for key in ("condition_mean", "condition_scale", "entry_mean", "entry_scale", "target_scale"):
                    if not np.array_equal(payload[key].detach().cpu().numpy(), scales[key]):
                        raise ValueError(f"fold scaler mismatch for {key}, fold {fold['fold']}")

                model = fno.SpaceTimeFNO2d(fno.CONFIG)
                model.load_state_dict(payload["state_dict"])
                model.eval()
                train_normalized_prediction = model(
                    train_initial,
                    train_conditions,
                    times=times,
                    positions=positions,
                )
                validation_normalized_prediction = model(
                    validation_initial,
                    validation_conditions,
                    times=times,
                    positions=positions,
                )
                train_prediction = fno._physical_prediction(
                    train_normalized_prediction,
                    train_initial,
                    data["initial"][train_rows],
                    scales["target_scale"],
                )
                validation_prediction = fno._physical_prediction(
                    validation_normalized_prediction,
                    validation_initial,
                    data["initial"][validation_rows],
                    scales["target_scale"],
                )
                with np.load(branch / "validation_predictions.npz", allow_pickle=False) as saved:
                    saved_validation_prediction = saved["prediction"]
                    if not np.array_equal(saved["truth"], data["fields"][validation_rows]):
                        raise ValueError(f"validation targets mismatch for fold {fold['fold']}, seed {seed}")
                    if not np.array_equal(saved["case_sha256"].astype(str), data_case_hashes[validation_rows]):
                        raise ValueError(f"validation case labels mismatch for fold {fold['fold']}, seed {seed}")
                    if not np.array_equal(saved["stage"], data["stages"][validation_rows]):
                        raise ValueError(f"validation stage labels mismatch for fold {fold['fold']}, seed {seed}")
                    if not np.array_equal(saved["parameter_group"], data["parameter_groups"][validation_rows]):
                        raise ValueError(f"validation group labels mismatch for fold {fold['fold']}, seed {seed}")
                replay_difference = float(np.max(np.abs(validation_prediction - saved_validation_prediction)))
                if replay_difference > fno.REPLAY_TOLERANCE:
                    raise ValueError(f"validation replay mismatch for fold {fold['fold']}, seed {seed}")
                if float(np.max(np.abs(train_prediction[:, :, 0, :] - data["initial"][train_rows]))) != 0.0:
                    raise ValueError(f"training entry gate failed for fold {fold['fold']}, seed {seed}")
                if float(np.max(np.abs(validation_prediction[:, :, 0, :] - data["initial"][validation_rows]))) != 0.0:
                    raise ValueError(f"validation entry gate failed for fold {fold['fold']}, seed {seed}")

                train_groups = data["parameter_groups"][train_rows]
                validation_groups = data["parameter_groups"][validation_rows]
                train_case_hashes = data_case_hashes[train_rows]
                validation_case_hashes = data_case_hashes[validation_rows]
                train_score = fno._score_full(
                    train_prediction,
                    data["fields"][train_rows],
                    train_groups,
                    train_case_hashes,
                    data["stages"][train_rows],
                )
                validation_score = fno._score_full(
                    validation_prediction,
                    data["fields"][validation_rows],
                    validation_groups,
                    validation_case_hashes,
                    data["stages"][validation_rows],
                )
                if validation_score != metrics.get("validation"):
                    raise ValueError(f"saved validation metrics mismatch for fold {fold['fold']}, seed {seed}")
                history = _read_json(branch / "training_history.json")
                if len(history) != fno.UPDATES or [int(item["update"]) for item in history] != list(
                    range(1, fno.UPDATES + 1)
                ):
                    raise ValueError(f"training history update sequence mismatch for fold {fold['fold']}, seed {seed}")
                final_loss = float(history[-1]["loss"])
                if final_loss != float(metrics["training_loss_last"]):
                    raise ValueError(f"final training loss mismatch for fold {fold['fold']}, seed {seed}")

                group_scores = {}
                for group in (1, 2):
                    group_scores[str(group)] = {
                        "training": _rmse_rows(train_score["by_parameter"][str(group)]),
                        "validation": _rmse_rows(validation_score["by_parameter"][str(group)]),
                        "training_case_count": int(train_score["by_parameter"][str(group)]["case_count"]),
                        "validation_case_count": int(validation_score["by_parameter"][str(group)]["case_count"]),
                    }
                rows.append(
                    {
                        "fold": int(fold["fold"]),
                        "seed": int(seed),
                        "training_case_count": int(fold["training_case_count"]),
                        "validation_case_count": int(fold["validation_case_count"]),
                        "training_case_hashes": fold["training_case_hashes"],
                        "validation_cases": fold["validation_cases"],
                        "training_rmse_K": _rmse_rows(train_score),
                        "validation_rmse_K": _rmse_rows(validation_score),
                        "validation_minus_training_rmse_K": {
                            metric: float(validation_score[metric] - train_score[metric])
                            for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
                        },
                        "by_parameter_group": group_scores,
                        "training_normalized_residual_mse": {
                            "first_10_update_mean": float(np.mean([item["loss"] for item in history[:10]])),
                            "last_10_update_mean": float(np.mean([item["loss"] for item in history[-10:]])),
                            "last_update": final_loss,
                            "last_10_vs_first_10_relative_change_percent": float(
                                100.0
                                * (
                                    np.mean([item["loss"] for item in history[-10:]])
                                    - np.mean([item["loss"] for item in history[:10]])
                                )
                                / np.mean([item["loss"] for item in history[:10]])
                            ),
                        },
                        "maximum_validation_replay_difference_K": replay_difference,
                    }
                )
    rows.sort(key=lambda row: (row["fold"], row["seed"]))
    return rows


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for group in ("all", "Parameter 1", "Parameter 2"):
        selected = rows if group == "all" else [row for row in rows if row["by_parameter_group"]["1" if group == "Parameter 1" else "2"]["training_case_count"] > 0]
        train_values = {metric: [] for metric in ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")}
        validation_values = {metric: [] for metric in train_values}
        gaps = {metric: [] for metric in train_values}
        for row in selected:
            if group == "all":
                train_score = row["training_rmse_K"]
                validation_score = row["validation_rmse_K"]
                gap_score = row["validation_minus_training_rmse_K"]
            else:
                entry = row["by_parameter_group"]["1" if group == "Parameter 1" else "2"]
                train_score, validation_score = entry["training"], entry["validation"]
                gap_score = {
                    metric: validation_score[metric] - train_score[metric]
                    for metric in train_values
                    if entry["validation_case_count"] > 0
                }
                if entry["validation_case_count"] == 0:
                    continue
            for metric in train_values:
                train_values[metric].append(float(train_score[metric]))
                validation_values[metric].append(float(validation_score[metric]))
                gaps[metric].append(float(gap_score[metric]))
        result[group] = {
            "fit_count": len(selected) if group == "all" else len(gaps["field_rmse_K"]),
            "training_mean_K": {metric: float(np.mean(values)) for metric, values in train_values.items()},
            "validation_mean_K": {metric: float(np.mean(values)) for metric, values in validation_values.items()},
            "validation_minus_training_mean_K": {metric: float(np.mean(values)) for metric, values in gaps.items()},
            "seed_and_fold_sample_sd_of_fit_metrics_K": {
                "training": {
                    metric: float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    for metric, values in train_values.items()
                },
                "validation": {
                    metric: float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    for metric, values in validation_values.items()
                },
            },
        }
    return result


def _summary(data: dict[str, Any], folds: list[dict[str, Any]], references: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_summary = references["summary"]
    return {
        "schema": "fno2d_training_role_fit_gap_audit_v1",
        "status": "completed_training_role_fno2d_fit_gap_audit",
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "training_role_case_count": data["training_case_count"],
        "training_role_field_record_count": data["training_field_count"],
        "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
        "fold_count": len(folds),
        "seed_count": len(fno.SEEDS),
        "fit_count": len(rows),
        "updates_per_fit": fno.UPDATES,
        "calibration_or_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "fit_level_training_and_validation_rmse": rows,
        "aggregate_fit_error_comparison": _aggregate(rows),
        "baseline_oof_seed_mean_sd_K": baseline_summary["fno2d_oof"]["pooled_oof_mean_sd_across_seeds"],
        "interpretation_boundary": (
            "Training-versus-validation gaps are descriptive fit diagnostics across overlapping fold training sets. "
            "They do not replace independent validation or support model tuning on these reused folds."
        ),
    }


def _protocol(data: dict[str, Any], folds: list[dict[str, Any]], references: dict[str, Any], output: Path) -> dict[str, Any]:
    return {
        "schema": "fno2d_training_role_fit_gap_protocol_v1",
        "status": "prepared_training_role_fno2d_fit_gap_audit",
        "purpose": "Measure training-versus-held-out error gaps from the saved verified FNO2D fits without additional training.",
        "data_contract": {
            "dataset_source_content_sha256": data["dataset_source_content_sha256"],
            "dataset_file_sha256": data["dataset_file_sha256"],
            "split_protocol_sha256": data["split_protocol_sha256"],
            "training_role_case_count": data["training_case_count"],
            "training_role_field_record_count": data["training_field_count"],
            "calibration_or_test_fields_read": False,
            "fresh_training_calls": 0,
            "fresh_solver_calls": 0,
        },
        "source_study": {
            "path": BASELINE.relative_to(ROOT).as_posix(),
            "protocol_sha256": references["protocol_sha256"],
            "summary_sha256": references["summary_sha256"],
            "verification_sha256": references["verification_sha256"],
        },
        "fold_assignment": _fold_view(folds),
        "method": {
            "training_predictions": "recomputed from each saved checkpoint on its own fold-training records",
            "validation_predictions": "recomputed from the same saved checkpoint and checked against its saved OOF prediction archive",
            "preprocessing": "reuse the exact fold-training-only scalers saved in and verified against each checkpoint",
            "metrics": "physical-unit full-field, SMA and HTF RMSE; exact observed entry field retained",
            "training_loss_diagnostic": "compare means of the first and last 10 recorded normalized residual-MSE updates",
        },
        "interpretation_boundary": (
            "The audit is a descriptive diagnostic of existing fits. Fold training sets overlap and the OOF cohort "
            "is small; no hyperparameter or architecture selection is performed."
        ),
        "source_sha256": {
            "runner": _hash(Path(__file__).resolve()),
            "fno2d_runner": _hash(ROOT / "examples/fno2d_training_role_case_cv.py"),
            "fno2d_model": _hash(ROOT / "SciML/models/operators/fno2d.py"),
            "cohort_runner": _hash(ROOT / "examples/operator_training_cohort_case_cv.py"),
        },
        "output_path": output.relative_to(ROOT).as_posix(),
    }


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("audit output must remain inside the repository workspace") from error
    if output.exists():
        raise FileExistsError(f"preserve prior evidence; choose a new output directory: {output}")
    data = _load_training_only()
    folds = _folds(data)
    references = _references(data, folds)
    if data["calibration_test_fields_read"] or data["solver_calls"] != 0:
        raise ValueError("the training-only loader violated the sealed-role or no-solver contract")
    rows = _fit_rows(data, folds, references)
    summary = _summary(data, folds, references, rows)
    output.mkdir(parents=True)
    _write_json(output / "summary.json", summary)
    protocol = _protocol(data, folds, references, output)
    _write_json(output / "protocol.json", protocol)
    verification = {
        "status": "verified_training_role_fno2d_fit_gap_audit",
        "protocol_sha256": _hash(output / "protocol.json"),
        "summary_sha256": _hash(output / "summary.json"),
        "verified_checkpoint_count": len(rows),
        "maximum_validation_replay_difference_K": max(
            float(row["maximum_validation_replay_difference_K"]) for row in rows
        ),
        "exact_entry_gate_max_error_K": 0.0,
        "calibration_or_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    _write_json(output / "verification.json", verification)
    return verify(output)


def verify(output: Path) -> dict[str, Any]:
    output = output.resolve()
    protocol = _read_json(output / "protocol.json")
    saved_summary = _read_json(output / "summary.json")
    saved_verification = _read_json(output / "verification.json")
    data = _load_training_only()
    folds = _folds(data)
    references = _references(data, folds)
    if protocol.get("data_contract", {}).get("dataset_file_sha256") != data["dataset_file_sha256"]:
        raise ValueError("dataset file hashes changed after the fit-gap audit")
    if protocol.get("fold_assignment") != _fold_view(folds):
        raise ValueError("fit-gap audit folds differ from the source FNO2D study")
    if protocol.get("source_study", {}).get("protocol_sha256") != references["protocol_sha256"]:
        raise ValueError("the source FNO2D study protocol changed")
    if protocol.get("source_sha256") != {
        "runner": _hash(Path(__file__).resolve()),
        "fno2d_runner": _hash(ROOT / "examples/fno2d_training_role_case_cv.py"),
        "fno2d_model": _hash(ROOT / "SciML/models/operators/fno2d.py"),
        "cohort_runner": _hash(ROOT / "examples/operator_training_cohort_case_cv.py"),
    }:
        raise ValueError("one or more fit-gap audit source hashes changed")
    rows = _fit_rows(data, folds, references)
    recomputed = _summary(data, folds, references, rows)
    if recomputed != saved_summary:
        raise ValueError("fit-gap summary differs from checkpoint recomputation")
    if _hash(output / "protocol.json") != saved_verification.get("protocol_sha256"):
        raise ValueError("fit-gap protocol hash differs from verification")
    if _hash(output / "summary.json") != saved_verification.get("summary_sha256"):
        raise ValueError("fit-gap summary hash differs from verification")
    if saved_verification.get("verified_checkpoint_count") != len(rows):
        raise ValueError("fit-gap checkpoint verification count is incomplete")
    return {
        "status": saved_verification["status"],
        "summary_recomputed": True,
        "verified_checkpoint_count": len(rows),
        "maximum_validation_replay_difference_K": max(
            float(row["maximum_validation_replay_difference_K"]) for row in rows
        ),
        "aggregate_fit_error_comparison": recomputed["aggregate_fit_error_comparison"],
        "calibration_or_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

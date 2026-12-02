"""Localize the largest Parameter 2 FNO2D OOF error from saved predictions only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FNO_STUDY = "fno2d_training_role_case_cv_20261202_r1"
OPERATOR_STUDY = "operator_training_cohort_case_cv_20261202_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_parameter2_localization_20261202_r4"
SEEDS = (20261121, 20261122, 20261123)
FOLDS = tuple(range(1, 7))
STAGES = (2, 4)
CHANNELS = ((0, "SMA strip"), (1, "HTF"))
TIME_POINTS = 50
SPACE_POINTS = 101

MODELS: tuple[tuple[str, str, str], ...] = (
    ("FNO2D", FNO_STUDY, "fno2d"),
    ("Dense field MLP", OPERATOR_STUDY, "dense_mlp"),
    ("Fourier-feature operator", OPERATOR_STUDY, "fourier_feature_operator"),
    ("DeepONet", OPERATOR_STUDY, "deeponet"),
)
PLOT_MODELS = ("FNO2D", "Dense field MLP", "Fourier-feature operator")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    payload = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8", newline="\n")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _fold_contract(protocol: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    result = []
    for fold in protocol["fold_assignment"]:
        validation = tuple(
            sorted(
                (str(case["case_sha256"]), int(case["parameter_group"]))
                for case in fold["validation_cases"]
            )
        )
        result.append(
            (
                int(fold["fold"]),
                tuple(sorted(map(str, fold["training_case_hashes"]))),
                validation,
            )
        )
    return tuple(sorted(result))


def _source_protocols() -> tuple[dict[str, dict[str, Any]], dict[int, dict[str, int]]]:
    records: dict[str, dict[str, Any]] = {}
    contracts: dict[int, dict[str, int]] = {}
    for study in (FNO_STUDY, OPERATOR_STUDY):
        base = ROOT / "evidence/local_studies" / study
        protocol_path = base / "protocol.json"
        summary_path = base / "summary.json"
        verification_path = base / "verification.json"
        protocol = _read_json(protocol_path)
        summary = _read_json(summary_path)
        verification = _read_json(verification_path)
        if protocol["data_contract"]["calibration_and_test_fields_read"] is not False:
            raise ValueError(f"source study does not seal calibration/test fields: {study}")
        protocol_solver_calls = protocol["data_contract"].get(
            "fresh_solver_calls", protocol["data_contract"].get("solver_calls")
        )
        if protocol_solver_calls != 0:
            raise ValueError(f"source study records a solver call: {study}")
        if not str(verification.get("status", "")).startswith("verified_"):
            raise ValueError(f"source study is not independently verified: {study}")
        if verification.get("fresh_solver_calls") != 0:
            raise ValueError(f"source verification records a solver call: {study}")
        if verification.get("calibration_and_test_fields_read") is not False:
            raise ValueError(f"source verification accessed calibration/test fields: {study}")
        if study == FNO_STUDY:
            if verification.get("fresh_training_calls") != 0:
                raise ValueError("FNO2D verification unexpectedly trained a model")
        elif verification.get("fresh_training_calls") != 0:
            raise ValueError("operator comparison verification unexpectedly trained a model")
        if study == FNO_STUDY:
            fno_contract = _fold_contract(protocol)
            if len(fno_contract) != 6:
                raise ValueError("FNO2D source protocol does not contain six folds")
            for fold in protocol["fold_assignment"]:
                groups: dict[str, int] = {}
                for case in fold["validation_cases"]:
                    groups[str(case["case_sha256"])] = int(case["parameter_group"])
                contracts[int(fold["fold"])] = groups
        else:
            if _fold_contract(protocol) != fno_contract:
                raise ValueError("operator and FNO2D source folds do not match")
        records[study] = {
            "protocol_sha256": _sha256(protocol_path),
            "summary_sha256": _sha256(summary_path),
            "verification_sha256": _sha256(verification_path),
            "protocol_status": protocol["status"],
            "summary_status": summary["status"],
            "verification_status": verification["status"],
            "dataset_source_content_sha256": protocol["data_contract"][
                "dataset_source_content_sha256"
            ],
            "fresh_solver_calls": 0,
            "calibration_and_test_fields_read": False,
        }
    if len({item["dataset_source_content_sha256"] for item in records.values()}) != 1:
        raise ValueError("source studies do not use the same archived dataset content")
    return records, contracts


def _collect_predictions() -> tuple[dict[str, Any], dict[str, Any]]:
    source_studies, fold_cases = _source_protocols()
    rows_by_model_seed: dict[str, dict[int, dict[tuple[str, int], np.ndarray]]] = {}
    truths: dict[tuple[str, int], np.ndarray] = {}
    groups: dict[str, int] = {}
    hashes_by_fold: dict[int, set[str]] = {fold: set() for fold in FOLDS}
    source_hashes: dict[str, str] = {}

    for model, study, directory_name in MODELS:
        study_root = ROOT / "evidence/local_studies" / study
        rows_by_model_seed[model] = {}
        for seed in SEEDS:
            rows: dict[tuple[str, int], np.ndarray] = {}
            for fold in FOLDS:
                path = (
                    study_root
                    / "neural"
                    / directory_name
                    / f"fold_{fold:02d}"
                    / f"seed_{seed}"
                    / "validation_predictions.npz"
                )
                if not path.is_file():
                    raise FileNotFoundError(path)
                source_hashes[path.relative_to(ROOT).as_posix()] = _sha256(path)
                expected_groups = fold_cases[fold]
                expected_keys = {
                    (case_hash, stage)
                    for case_hash in expected_groups
                    for stage in STAGES
                }
                with np.load(path, allow_pickle=False) as archive:
                    required = {"prediction", "truth", "parameter_group", "case_sha256", "stage"}
                    if not required.issubset(archive.files):
                        raise ValueError(f"prediction archive is missing fields: {path}")
                    prediction = np.asarray(archive["prediction"], dtype=np.float64)
                    truth = np.asarray(archive["truth"], dtype=np.float64)
                    parameter_group = np.asarray(archive["parameter_group"], dtype=np.int64)
                    case_hashes = archive["case_sha256"].astype(str)
                    stages = np.asarray(archive["stage"], dtype=np.int64)
                if prediction.shape != truth.shape or prediction.shape[1:] != (2, TIME_POINTS, SPACE_POINTS):
                    raise ValueError(f"unexpected prediction shape in {path}: {prediction.shape}")
                if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
                    raise ValueError(f"non-finite prediction or truth in {path}")
                actual_keys = {(case_hashes[i], int(stages[i])) for i in range(len(stages))}
                if actual_keys != expected_keys or len(actual_keys) != len(stages):
                    raise ValueError(f"saved validation rows do not match frozen fold {fold}: {path}")
                for i, stage in enumerate(stages):
                    case_hash = str(case_hashes[i])
                    key = (case_hash, int(stage))
                    group = int(parameter_group[i])
                    if group != expected_groups[case_hash]:
                        raise ValueError(f"parameter group differs from the frozen fold: {path}")
                    if case_hash in groups and groups[case_hash] != group:
                        raise ValueError(f"case parameter group changes across sources: {case_hash}")
                    groups[case_hash] = group
                    hashes_by_fold[fold].add(case_hash)
                    if key in rows:
                        raise ValueError(f"duplicate case/stage output in {path}: {key}")
                    if key in truths and not np.array_equal(truths[key], truth[i]):
                        raise ValueError(f"saved target field differs across model runs: {key}")
                    truths.setdefault(key, truth[i].copy())
                    rows[key] = prediction[i].copy()
            if len(rows) != 74:
                raise ValueError(f"expected 74 OOF stage fields for {model}, seed {seed}; found {len(rows)}")
            rows_by_model_seed[model][seed] = rows

    expected_hashes = {case_hash for fold in FOLDS for case_hash in fold_cases[fold]}
    if len(expected_hashes) != 37 or set(groups) != expected_hashes:
        raise ValueError("source predictions do not cover the frozen 37-condition training role")
    if len([value for value in groups.values() if value == 1]) != 31:
        raise ValueError("the training role should contain 31 Parameter 1 cases")
    if len([value for value in groups.values() if value == 2]) != 6:
        raise ValueError("the training role should contain six Parameter 2 cases")
    reference_keys = set(rows_by_model_seed["FNO2D"][SEEDS[0]])
    if len(truths) != 74 or any(set(rows) != reference_keys for model in rows_by_model_seed.values() for rows in model.values()):
        raise ValueError("model OOF keys do not align exactly")
    if not all(hashes_by_fold[fold] == set(fold_cases[fold]) for fold in FOLDS):
        raise ValueError("saved folds do not match the protocol case assignments")

    cases = sorted(case_hash for case_hash, group in groups.items() if group == 2)
    predictions = np.empty(
        (len(MODELS), len(SEEDS), len(cases), len(STAGES), 2, TIME_POINTS, SPACE_POINTS),
        dtype=np.float64,
    )
    truth = np.empty((len(cases), len(STAGES), 2, TIME_POINTS, SPACE_POINTS), dtype=np.float64)
    for case_index, case_hash in enumerate(cases):
        for stage_index, stage in enumerate(STAGES):
            truth[case_index, stage_index] = truths[(case_hash, stage)]
            for model_index, (model, _, _) in enumerate(MODELS):
                for seed_index, seed in enumerate(SEEDS):
                    predictions[model_index, seed_index, case_index, stage_index] = rows_by_model_seed[
                        model
                    ][seed][(case_hash, stage)]

    bundle = {
        "predictions": predictions,
        "truth": truth,
        "case_sha256": np.asarray(cases, dtype="U64"),
        "parameter_group": np.full(len(cases), 2, dtype=np.int64),
        "models": np.asarray([model for model, _, _ in MODELS], dtype="U64"),
        "seeds": np.asarray(SEEDS, dtype=np.int64),
        "stages": np.asarray(STAGES, dtype=np.int64),
    }
    provenance = {
        "source_studies": source_studies,
        "source_prediction_file_count": len(source_hashes),
        "source_prediction_sha256": dict(sorted(source_hashes.items())),
        "training_role_case_count": len(expected_hashes),
        "training_role_parameter_group_counts": {"Parameter 1": 31, "Parameter 2": 6},
        "parameter_2_case_sha256": cases,
    }
    return bundle, provenance


def _save_bundle(path: Path, bundle: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **bundle)


def _load_bundle(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        bundle = {key: archive[key] for key in archive.files}
    expected = {"predictions", "truth", "case_sha256", "parameter_group", "models", "seeds", "stages"}
    if set(bundle) != expected:
        raise ValueError("compact prediction bundle fields differ from the registered schema")
    if bundle["predictions"].shape != (4, 3, 6, 2, 2, TIME_POINTS, SPACE_POINTS):
        raise ValueError(f"unexpected compact prediction bundle shape: {bundle['predictions'].shape}")
    if bundle["truth"].shape != (6, 2, 2, TIME_POINTS, SPACE_POINTS):
        raise ValueError(f"unexpected compact target bundle shape: {bundle['truth'].shape}")
    if bundle["case_sha256"].shape != (6,) or not np.all(bundle["parameter_group"] == 2):
        raise ValueError("compact bundle must contain the six Parameter 2 OOF cases only")
    if not np.isfinite(bundle["predictions"]).all() or not np.isfinite(bundle["truth"]).all():
        raise ValueError("compact prediction bundle contains non-finite data")
    return bundle


def _mean_sd(values: list[float]) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)),
        "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "seed_values": [float(value) for value in values],
    }


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _build_summary(bundle: dict[str, np.ndarray], protocol: dict[str, Any]) -> dict[str, Any]:
    predictions = bundle["predictions"]
    truth = bundle["truth"]
    case_hashes = bundle["case_sha256"].astype(str).tolist()
    model_names = bundle["models"].astype(str).tolist()
    seeds = bundle["seeds"].astype(int).tolist()
    stages = bundle["stages"].astype(int).tolist()
    case_metrics: list[dict[str, Any]] = []
    for case_index, case_hash in enumerate(case_hashes):
        models: dict[str, Any] = {}
        for model_index, model in enumerate(model_names):
            values = [
                _rmse(predictions[model_index, seed_index, case_index] - truth[case_index])
                for seed_index in range(len(seeds))
            ]
            models[model] = _mean_sd(values)
        case_metrics.append({"case_sha256": case_hash, "models": models})
    case_metrics.sort(key=lambda item: item["models"]["FNO2D"]["mean"], reverse=True)
    worst = case_metrics[0]
    worst_case_index = case_hashes.index(worst["case_sha256"])

    per_stage_field: list[dict[str, Any]] = []
    time_bins = np.array_split(np.arange(1, TIME_POINTS), 5)
    space_bins = np.array_split(np.arange(SPACE_POINTS), 5)
    post_entry_time_profile: list[dict[str, Any]] = []
    time_bin_metrics: list[dict[str, Any]] = []
    space_bin_metrics: list[dict[str, Any]] = []
    time_space_bins: list[dict[str, Any]] = []
    top_decile_share: list[dict[str, Any]] = []
    entry_gate: dict[str, float] = {}

    for model_index, model in enumerate(model_names):
        entry_gate[model] = float(
            np.max(
                np.abs(
                    predictions[model_index, :, worst_case_index, :, :, 0, :]
                    - truth[worst_case_index, None, :, :, 0, :]
                )
            )
        )

    for stage_index, stage in enumerate(stages):
        for channel_index, (_, channel_name) in enumerate(CHANNELS):
            stage_field: dict[str, Any] = {"stage": stage, "field": channel_name, "models": {}}
            for model_index, model in enumerate(model_names):
                residuals = [
                    predictions[model_index, seed_index, worst_case_index, stage_index, channel_index]
                    - truth[worst_case_index, stage_index, channel_index]
                    for seed_index in range(len(seeds))
                ]
                stage_field["models"][model] = _mean_sd([_rmse(item) for item in residuals])
                stage_field["models"][model]["post_entry_mean_signed_error_K"] = _mean_sd(
                    [float(np.mean(item[1:, :])) for item in residuals]
                )
            per_stage_field.append(stage_field)

            for model_index, model in enumerate(model_names):
                profile = np.sqrt(
                    np.mean(
                        np.square(
                            predictions[model_index, :, worst_case_index, stage_index, channel_index]
                            - truth[worst_case_index, stage_index, channel_index][None, :, :]
                        ),
                        axis=(0, 2),
                    )
                )
                peak_index = int(np.argmax(profile[1:]) + 1)
                post_entry_time_profile.append(
                    {
                        "stage": stage,
                        "field": channel_name,
                        "model": model,
                        "rmse_by_time_index_K": [float(value) for value in profile],
                        "post_entry_peak_time_index": peak_index,
                        "post_entry_peak_normalized_time": peak_index / (TIME_POINTS - 1),
                        "post_entry_peak_rmse_K": float(profile[peak_index]),
                    }
                )

            for bin_index, indices in enumerate(time_bins, start=1):
                models_in_bin: dict[str, Any] = {}
                for model_index, model in enumerate(model_names):
                    bin_residuals = [
                        predictions[
                            model_index, seed_index, worst_case_index, stage_index, channel_index
                        ][indices]
                        - truth[worst_case_index, stage_index, channel_index][indices]
                        for seed_index in range(len(seeds))
                    ]
                    seed_values = [
                        _rmse(item) for item in bin_residuals
                    ]
                    models_in_bin[model] = _mean_sd(seed_values)
                    models_in_bin[model]["mean_signed_error_K"] = _mean_sd(
                        [float(np.mean(item)) for item in bin_residuals]
                    )
                time_bin_metrics.append(
                    {
                        "stage": stage,
                        "field": channel_name,
                        "bin": bin_index,
                        "time_index_start": int(indices[0]),
                        "time_index_end": int(indices[-1]),
                        "normalized_time_start": float(indices[0] / (TIME_POINTS - 1)),
                        "normalized_time_end": float(indices[-1] / (TIME_POINTS - 1)),
                        "models": models_in_bin,
                    }
                )

            for bin_index, indices in enumerate(space_bins, start=1):
                models_in_bin = {}
                for model_index, model in enumerate(model_names):
                    seed_values = [
                        _rmse(
                            predictions[model_index, seed_index, worst_case_index, stage_index, channel_index, 1:, :][
                                :, indices
                            ]
                            - truth[worst_case_index, stage_index, channel_index, 1:, :][:, indices]
                        )
                        for seed_index in range(len(seeds))
                    ]
                    models_in_bin[model] = _mean_sd(seed_values)
                space_bin_metrics.append(
                    {
                        "stage": stage,
                        "field": channel_name,
                        "bin": bin_index,
                        "normalized_space_start": float(indices[0] / (SPACE_POINTS - 1)),
                        "normalized_space_end": float(indices[-1] / (SPACE_POINTS - 1)),
                        "models": models_in_bin,
                    }
                )

            for time_bin, time_indices in enumerate(time_bins, start=1):
                row = []
                for space_bin, space_indices in enumerate(space_bins, start=1):
                    models_in_bin = {}
                    for model_index, model in enumerate(model_names):
                        error = (
                            predictions[
                                model_index, :, worst_case_index, stage_index, channel_index
                            ][:, time_indices, :][:, :, space_indices]
                            - truth[worst_case_index, stage_index, channel_index][time_indices, :][
                                :, space_indices
                            ][None, :, :]
                        )
                        models_in_bin[model] = _rmse(error)
                    row.append(
                        {
                            "time_bin": time_bin,
                            "space_bin": space_bin,
                            "models_rmse_K": models_in_bin,
                        }
                    )
                time_space_bins.append({"stage": stage, "field": channel_name, "bins": row})

            for model_index, model in enumerate(model_names):
                error = (
                    predictions[model_index, :, worst_case_index, stage_index, channel_index]
                    - truth[worst_case_index, stage_index, channel_index][None, :, :]
                )
                squared_by_grid_cell = np.mean(np.square(error[:, 1:, :]), axis=0)
                flat = squared_by_grid_cell.ravel()
                top_count = max(1, int(np.ceil(flat.size * 0.10)))
                share = float(np.partition(flat, -top_count)[-top_count:].sum() / flat.sum())
                top_decile_share.append(
                    {
                        "stage": stage,
                        "field": channel_name,
                        "model": model,
                        "top_spatial_time_decile_share_of_post_entry_squared_error": share,
                    }
                )

    return {
        "schema": "fno2d_parameter2_oof_localization_v1",
        "status": "completed_saved_oof_parameter2_error_localization",
        "dataset_source_content_sha256": protocol["dataset_source_content_sha256"],
        "training_role_case_count": 37,
        "parameter_2_oof_case_count": 6,
        "model_count": len(model_names),
        "seed_count": len(seeds),
        "fold_count": len(FOLDS),
        "source_prediction_rows_verified": 74 * len(MODELS) * len(seeds),
        "parameter_2_case_ranking_by_fno2d_error": case_metrics,
        "worst_parameter_2_case_sha256": worst["case_sha256"],
        "worst_case_model_rmse_K": worst["models"],
        "worst_case_entry_gate_max_abs_error_K": entry_gate,
        "worst_case_per_stage_field_rmse_K": per_stage_field,
        "worst_case_post_entry_time_profile": post_entry_time_profile,
        "worst_case_post_entry_time_bins": time_bin_metrics,
        "worst_case_post_entry_space_bins": space_bin_metrics,
        "worst_case_post_entry_time_space_bins": time_space_bins,
        "worst_case_top_decile_error_contribution": top_decile_share,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "calibration_and_test_fields_read": False,
        "interpretation_boundary": (
            "This is post-hoc localization of one case-grouped OOF Parameter 2 condition from a six-case cohort. "
            "It is descriptive only and must not be used to tune this cross-validation result or to claim transfer."
        ),
    }


def _plot(bundle: dict[str, np.ndarray], summary: dict[str, Any], output: Path) -> None:
    model_names = bundle["models"].astype(str).tolist()
    plot_model_indices = [model_names.index(model) for model in PLOT_MODELS]
    case_hashes = bundle["case_sha256"].astype(str).tolist()
    case_index = case_hashes.index(summary["worst_parameter_2_case_sha256"])
    stage_values = bundle["stages"].astype(int).tolist()
    stage_index_by_value = {stage: index for index, stage in enumerate(stage_values)}
    rows = (
        (2, 0, "Stage 2 · SMA strip"),
        (2, 1, "Stage 2 · HTF"),
        (4, 0, "Stage 4 · SMA strip"),
        (4, 1, "Stage 4 · HTF"),
    )
    error_maps: list[list[np.ndarray]] = []
    for stage, channel_index, _ in rows:
        stage_index = stage_index_by_value[stage]
        row_maps = []
        for model_index in plot_model_indices:
            residual = (
                bundle["predictions"][model_index, :, case_index, stage_index, channel_index]
                - bundle["truth"][case_index, stage_index, channel_index][None, :, :]
            )
            row_maps.append(np.sqrt(np.mean(np.square(residual), axis=0)))
        error_maps.append(row_maps)
    global_vmax = float(np.quantile(np.concatenate([item.ravel() for row in error_maps for item in row]), 0.995))
    global_vmax = max(global_vmax, 1e-8)

    figure, axes = plt.subplots(4, 3, figsize=(15.0, 11.2), constrained_layout=True)
    figure.suptitle(
        "Parameter 2 outlier · seed-pooled OOF field error",
        fontsize=17,
        fontweight="bold",
    )
    for column, model in enumerate(PLOT_MODELS):
        axes[0, column].set_title(model, fontsize=12, fontweight="bold", pad=12)
    image = None
    for row_index, (stage, channel_index, row_label) in enumerate(rows):
        stage_index = stage_index_by_value[stage]
        for column, (model, error_map) in enumerate(zip(PLOT_MODELS, error_maps[row_index])):
            axis = axes[row_index, column]
            image = axis.imshow(
                error_map,
                extent=(0.0, 1.0, 0.0, 1.0),
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                cmap="magma",
                vmin=0.0,
                vmax=global_vmax,
            )
            rmse = summary["worst_case_per_stage_field_rmse_K"][row_index]["models"][model]["mean"]
            axis.text(
                0.98,
                0.96,
                f"RMSE {rmse:.2f} K",
                transform=axis.transAxes,
                ha="right",
                va="top",
                color="white",
                fontsize=9,
                bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none", "pad": 2},
            )
            if column == 0:
                axis.set_ylabel(f"{row_label}\nNormalized time")
            if row_index == len(rows) - 1:
                axis.set_xlabel("Normalized spatial coordinate")
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(0.0, 1.0)
            axis.set_xticks((0.0, 0.25, 0.5, 0.75, 1.0))
            axis.set_yticks((0.0, 0.25, 0.5, 0.75, 1.0))
            axis.tick_params(labelsize=8)
    assert image is not None
    figure.colorbar(
        image,
        ax=axes.ravel().tolist(),
        shrink=0.82,
        pad=0.025,
        label=f"RMS absolute error (K); clipped at global P99.5 ({global_vmax:.2f} K)",
    )
    figure.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Preserve prior evidence; choose a new output directory: {output}")
    bundle, provenance = _collect_predictions()
    output.mkdir(parents=True)
    bundle_path = output / "parameter2_oof_predictions.npz"
    _save_bundle(bundle_path, bundle)

    fno_protocol = _read_json(ROOT / "evidence/local_studies" / FNO_STUDY / "protocol.json")
    protocol = {
        "schema": "fno2d_parameter2_oof_localization_protocol_v1",
        "status": "prepared_saved_oof_parameter2_error_localization",
        "purpose": "Localize the largest FNO2D Parameter 2 OOF error using saved predictions only; no tuning or promotion.",
        "dataset_source_content_sha256": fno_protocol["data_contract"]["dataset_source_content_sha256"],
        "source_studies": provenance["source_studies"],
        "source_prediction_file_count": provenance["source_prediction_file_count"],
        "source_prediction_sha256": provenance["source_prediction_sha256"],
        "frozen_role_contract": {
            "training_case_count": 37,
            "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
            "fold_count": 6,
            "held_out_parameter_2_cases": provenance["parameter_2_case_sha256"],
            "seeds": list(SEEDS),
            "stages": list(STAGES),
            "field_shape_channel_time_space": [2, 2, TIME_POINTS, SPACE_POINTS],
            "fields": ["SMA strip", "HTF"],
            "normalized_time": "uniform indices 0..49 mapped to [0, 1]; time index 0 is the exact entry field",
            "normalized_space": "uniform indices 0..100 mapped to [0, 1]",
        },
        "access_contract": {
            "inputs_read": "saved validation_predictions.npz files from the two verified training-role studies",
            "raw_hdf5_fields_read": False,
            "calibration_and_test_fields_read": False,
            "fresh_training_calls": 0,
            "fresh_solver_calls": 0,
            "tuning_or_model_selection": False,
        },
        "derived_bundle": {
            "path": bundle_path.relative_to(ROOT).as_posix(),
            "sha256": _sha256(bundle_path),
            "contains_only_parameter_group": "Parameter 2",
            "case_count": 6,
            "model_count": len(MODELS),
            "seed_count": len(SEEDS),
            "training_role_oof_stage_fields": 74,
        },
        "selection_rule": "Rank the six held-out Parameter 2 conditions by their seed-mean FNO2D RMSE pooled over stages, fields, time and space; localize the highest-error condition post hoc.",
    }
    _write_json(output / "protocol.json", protocol)
    summary = _build_summary(bundle, protocol)
    _write_json(output / "summary.json", summary)
    figure_path = output / "parameter2_error_localization.png"
    _plot(bundle, summary, figure_path)
    verification = {
        "status": "verified_saved_oof_parameter2_error_localization",
        "source_prediction_files_verified": provenance["source_prediction_file_count"],
        "all_source_folds_match": True,
        "source_targets_identical_across_models_and_seeds": True,
        "compact_bundle_sha256": _sha256(bundle_path),
        "protocol_sha256": _sha256(output / "protocol.json"),
        "summary_sha256": _sha256(output / "summary.json"),
        "figure_sha256": _sha256(figure_path),
        "worst_parameter_2_case_sha256": summary["worst_parameter_2_case_sha256"],
        "worst_case_entry_gate_max_abs_error_K": summary[
            "worst_case_entry_gate_max_abs_error_K"
        ],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "calibration_and_test_fields_read": False,
    }
    _write_json(output / "verification.json", verification)
    return verify(output)


def verify(output: Path) -> dict[str, Any]:
    output = output.resolve()
    protocol = _read_json(output / "protocol.json")
    saved_summary = _read_json(output / "summary.json")
    saved_verification = _read_json(output / "verification.json")
    bundle_path = output / "parameter2_oof_predictions.npz"
    figure_path = output / "parameter2_error_localization.png"
    if protocol.get("status") != "prepared_saved_oof_parameter2_error_localization":
        raise ValueError("unexpected localization protocol status")
    if protocol["access_contract"] != {
        "inputs_read": "saved validation_predictions.npz files from the two verified training-role studies",
        "raw_hdf5_fields_read": False,
        "calibration_and_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "tuning_or_model_selection": False,
    }:
        raise ValueError("localization access contract is not read-only")
    bundle = _load_bundle(bundle_path)
    if _sha256(bundle_path) != protocol["derived_bundle"]["sha256"]:
        raise ValueError("compact prediction bundle hash differs from protocol.json")
    if _sha256(bundle_path) != saved_verification["compact_bundle_sha256"]:
        raise ValueError("compact prediction bundle hash differs from verification.json")
    actual_summary = _build_summary(bundle, protocol)
    if actual_summary != saved_summary:
        raise ValueError("summary.json differs from a fresh recomputation from the compact OOF bundle")
    expected_hashes = {
        "protocol_sha256": _sha256(output / "protocol.json"),
        "summary_sha256": _sha256(output / "summary.json"),
        "figure_sha256": _sha256(figure_path),
    }
    for key, value in expected_hashes.items():
        if saved_verification.get(key) != value:
            raise ValueError(f"artifact hash differs from verification.json: {key}")
    if saved_verification.get("fresh_training_calls") != 0 or saved_verification.get("fresh_solver_calls") != 0:
        raise ValueError("verification reports fresh computation outside the saved-prediction analysis")
    if saved_verification.get("calibration_and_test_fields_read") is not False:
        raise ValueError("verification reports calibration/test field access")
    return {
        "status": saved_verification["status"],
        "source_prediction_files_verified": saved_verification["source_prediction_files_verified"],
        "compact_bundle_sha256": saved_verification["compact_bundle_sha256"],
        "summary_recomputed": True,
        "figure_hash_matches": True,
        "worst_parameter_2_case_sha256": saved_summary["worst_parameter_2_case_sha256"],
        "worst_case_entry_gate_max_abs_error_K": saved_summary[
            "worst_case_entry_gate_max_abs_error_K"
        ],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "calibration_and_test_fields_read": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

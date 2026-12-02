"""Screen invalid-label inclusion at matched sample count on the WP2 train role."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from SciML.models.v12.learning_ensemble import LearningEnsemble
from examples.wp2_parameter_stratified_scalar_cv import (
    DATA_PATH, EPOCHS, LABEL_PATH, MEMBERS, SEEDS,
    make_folds, metric_arrays, read_inputs, row_indices, sha256_file, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1"
OUTPUT_NAME = "evidence/local_studies/wp2_invalid_row_matched_n_20261201_r1"
MATCH_SEEDS = (3101, 3102, 3103)


def matched_training_ids(data: dict[str, Any], fold: dict[str, Any], match_seed: int) -> list[str]:
    valid_ids = fold["policies"]["valid_physics_train_only"]["training_case_ids"]
    valid_ix = row_indices(data, valid_ids)
    train_ix = np.flatnonzero(data["split"] == "train")
    invalid_ix = np.asarray([i for i in train_ix
                             if data["labels"][data["ids"][i]] != "valid_physics_case"], dtype=int)
    retained: list[int] = []
    rng = np.random.default_rng(match_seed)
    for group in (1, 2):
        candidates = valid_ix[data["groups"][valid_ix] == group].copy()
        invalid_group = invalid_ix[data["groups"][invalid_ix] == group]
        if len(candidates) <= len(invalid_group):
            raise ValueError("Cannot replace invalid cases while preserving valid cases in each group")
        rng.shuffle(candidates)
        retained.extend(candidates[len(invalid_group):].tolist())
        retained.extend(invalid_group.tolist())
    result = np.asarray(sorted(retained), dtype=int)
    if len(result) != len(valid_ix):
        raise ValueError("Matched subset does not preserve the valid-only sample count")
    expected_groups = {group: int(np.sum(data["groups"][valid_ix] == group)) for group in (1, 2)}
    actual_groups = {group: int(np.sum(data["groups"][result] == group)) for group in (1, 2)}
    if expected_groups != actual_groups:
        raise ValueError("Matched subset changed parameter-group counts")
    return data["ids"][result].tolist()


def summarize(prediction: np.ndarray, truth: np.ndarray, groups: np.ndarray,
              targets: list[str]) -> dict[str, Any]:
    scopes = {"all_valid_oof": np.ones(len(groups), dtype=bool),
              "Parameter 1": groups == 1, "Parameter 2": groups == 2}
    output: dict[str, Any] = {}
    for scope, mask in scopes.items():
        run_scores = [metric_arrays(pred[mask], truth[mask])
                      for pred in prediction.reshape(-1, *truth.shape)]
        output[scope] = {}
        for metric in ("rmse", "mae"):
            values = np.asarray([row[metric] for row in run_scores], dtype=float)
            mean = values.mean(axis=0)
            sd = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(len(targets))
            output[scope][metric] = {
                target: {"mean": float(mean[i]), "sd_across_seed_and_subset_draw": float(sd[i]),
                         "values_by_run": values[:, i].tolist()}
                for i, target in enumerate(targets)
            }
    return output


def invalid_label_counts(data: dict[str, Any], invalid_ids: list[str]) -> dict[str, int]:
    labels = sorted({data["labels"][case_id] for case_id in invalid_ids})
    return {label: sum(data["labels"][case_id] == label for case_id in invalid_ids)
            for label in labels}


def verify(output: Path) -> dict[str, Any]:
    data = read_inputs()
    protocol_path, summary_path = output / "protocol.json", output / "summary.json"
    pred_path = output / "predictions.npz"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_source_hashes = {
        "data": DATA_PATH,
        "labels": LABEL_PATH,
        "reference_protocol": REFERENCE / "protocol.json",
        "reference_summary": REFERENCE / "summary.json",
        "reference_predictions": REFERENCE / "predictions.npz",
    }
    for name, path in expected_source_hashes.items():
        if protocol["source_hashes"].get(name) != sha256_file(path):
            raise ValueError(f"Source hash changed: {name}")
    folds = make_folds(data)
    reference_protocol = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    if folds != reference_protocol["folding"]["folds"]:
        raise ValueError("Matched-N fold map differs from the committed train-role CV")
    train_ids = set(data["ids"][data["split"] == "train"].tolist())
    scored_ids = sorted({case_id for fold in folds for case_id in fold["validation_case_ids"]})
    if len(scored_ids) != 29:
        raise ValueError("Expected the same 29 valid train-role OOF cases")
    valid_lookup = {case_id: row for row, case_id in enumerate(scored_ids)}
    with np.load(pred_path, allow_pickle=False) as archive:
        saved = {name: archive[name].copy() for name in archive.files}
    if saved["case_ids"].astype(str).tolist() != scored_ids:
        raise ValueError("Saved case ordering differs from the reference fold map")
    ix = row_indices(data, scored_ids)
    if not np.array_equal(saved["truth"], data["y"][ix]):
        raise ValueError("Saved truth array does not match the training-role source rows")
    if not np.array_equal(saved["parameter_group"], data["groups"][ix]):
        raise ValueError("Saved group labels do not match source features")
    with np.load(REFERENCE / "predictions.npz", allow_pickle=False) as archive:
        reference_fold = archive["fold"].copy()
    if not np.array_equal(saved["fold"], reference_fold):
        raise ValueError("Saved fold assignments differ from the reference study")
    if saved["mixed_predictions"].shape != (len(MATCH_SEEDS), len(SEEDS), 29, 6):
        raise ValueError("Unexpected matched-N prediction shape")

    replay_count = 0
    verified_checkpoints: dict[str, str] = {}
    for fold_index, fold in enumerate(folds):
        val_ids = fold["validation_case_ids"]
        val_ix = row_indices(data, val_ids)
        positions = np.asarray([valid_lookup[case_id] for case_id in val_ids], dtype=int)
        fold_draws = protocol["training_draws"][fold_index]
        if len(fold_draws) != len(MATCH_SEEDS):
            raise ValueError("Unexpected number of matched subset draws")
        for draw_index, draw in enumerate(fold_draws):
            expected_seed = MATCH_SEEDS[draw_index] + fold["fold"] * 100
            if draw["selection_seed"] != expected_seed:
                raise ValueError("Matched subset selection seed differs from the frozen schedule")
            expected_ids = matched_training_ids(data, fold, draw["selection_seed"])
            if expected_ids != draw["training_case_ids"]:
                raise ValueError("Matched training subset does not replay from its selection seed")
            fit_ix = row_indices(data, expected_ids)
            if set(expected_ids) - train_ids or len(set(expected_ids) & set(val_ids)):
                raise ValueError("Matched training rows leave the original train role or overlap validation")
            valid_fit = fold["policies"]["valid_physics_train_only"]
            if len(fit_ix) != valid_fit["training_count"]:
                raise ValueError("Matched training count differs from the valid-only reference")
            expected_group_counts = {1: valid_fit["training_group_counts"]["Parameter 1"],
                                     2: valid_fit["training_group_counts"]["Parameter 2"]}
            actual_group_counts = {group: int(np.sum(data["groups"][fit_ix] == group)) for group in (1, 2)}
            if actual_group_counts != expected_group_counts:
                raise ValueError("Matched training sample did not preserve group counts")
            invalid_ids = {case_id for case_id in expected_ids
                           if data["labels"][case_id] != "valid_physics_case"}
            if invalid_ids != set(saved["invalid_case_ids"].astype(str).tolist()):
                raise ValueError("Every fit must contain exactly the eight reconciled invalid training rows")
            for seed_index, seed in enumerate(SEEDS):
                relative = Path("checkpoints") / f"draw_{draw_index + 1:02d}" / f"fold_{fold['fold']:02d}_seed_{seed}.pt"
                checkpoint = output / relative
                model = LearningEnsemble.load(checkpoint)
                if list(model.training_ids) != expected_ids:
                    raise ValueError(f"Checkpoint training IDs differ: {relative.as_posix()}")
                replay = model.predict_members(data["x"][val_ix]).mean(axis=0)
                predicted = saved["mixed_predictions"][draw_index, seed_index, positions]
                if not np.array_equal(replay, predicted):
                    raise ValueError(f"Checkpoint replay mismatch: {relative.as_posix()}")
                verified_checkpoints[relative.as_posix()] = sha256_file(checkpoint)
                replay_count += 1

    recomputed = summarize(saved["mixed_predictions"], saved["truth"], saved["parameter_group"], data["targets"])
    if recomputed != summary["matched_n_metrics"]:
        raise ValueError("Matched-N metrics do not recompute from saved predictions")
    with np.load(REFERENCE / "predictions.npz", allow_pickle=False) as archive:
        reference = {name: archive[name].copy() for name in archive.files}
    valid_index = 1
    valid_pred = reference["mlp_by_policy_seed"][valid_index]
    reference_metrics = summarize(valid_pred, reference["truth"], reference["parameter_group"], data["targets"])
    if reference_metrics != summary["valid_only_reference_metrics"]:
        raise ValueError("Reference valid-only metrics do not match the frozen earlier study")
    expected_invalid_counts = invalid_label_counts(data, saved["invalid_case_ids"].astype(str).tolist())
    if protocol["matched_design"].get("invalid_train_label_counts") != expected_invalid_counts:
        raise ValueError("Invalid training-label composition differs from the frozen audit")
    if summary.get("invalid_training_label_counts") != expected_invalid_counts:
        raise ValueError("Summary invalid-label counts differ from the source audit")
    if summary.get("checkpoint_sha256") != verified_checkpoints:
        raise ValueError("Checkpoint hashes differ from the summary manifest")
    actual_artifacts = {
        path.relative_to(output).as_posix(): sha256_file(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name not in {"summary.json", "verification.json"}
    }
    if summary.get("artifact_sha256") != actual_artifacts:
        raise ValueError("Study artifact hashes differ from the summary manifest")
    return {"status": "verified_wp2_invalid_row_matched_n_screen",
            "protocol_sha256": sha256_file(protocol_path), "summary_sha256": sha256_file(summary_path),
            "prediction_sha256": sha256_file(pred_path),
            "data_sha256": sha256_file(DATA_PATH), "label_audit_sha256": sha256_file(LABEL_PATH),
            "reference_prediction_sha256": sha256_file(REFERENCE / "predictions.npz"),
            "same_29_valid_oof_cases": True, "group_counts_preserved": True,
            "training_ids_confined_to_original_train_role": True,
            "invalid_training_label_composition_verified": expected_invalid_counts,
            "invalid_rows_scored": 0, "exact_checkpoint_replays": replay_count,
            "expected_checkpoint_replays": len(folds) * len(MATCH_SEEDS) * len(SEEDS),
            "checkpoint_hashes_verified": True, "study_artifact_hashes_verified": True,
            "metrics_recomputed": True, "calibration_or_test_rows_used": False,
            "fresh_training_calls": 0, "fresh_physical_solver_calls": 0}


def run(output: Path) -> dict[str, Any]:
    output = output if output.is_absolute() else ROOT / output
    output = output.resolve()
    evidence_root = (ROOT / "evidence/local_studies").resolve()
    if not output.is_relative_to(evidence_root) or output == evidence_root:
        raise ValueError("Output must be a new directory below evidence/local_studies")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing study: {output}")
    data = read_inputs()
    folds = make_folds(data)
    reference_protocol_path = REFERENCE / "protocol.json"
    reference_summary_path = REFERENCE / "summary.json"
    reference_predictions_path = REFERENCE / "predictions.npz"
    if not all(path.is_file() for path in (reference_protocol_path, reference_summary_path, reference_predictions_path)):
        raise FileNotFoundError("The verified train-role CV bundle is incomplete")
    with np.load(reference_predictions_path, allow_pickle=False) as archive:
        reference = {name: archive[name].copy() for name in archive.files}
    ids = reference["case_ids"].astype(str).tolist()
    if len(ids) != 29 or set(ids) != {case_id for f in folds for case_id in f["validation_case_ids"]}:
        raise ValueError("Reference predictions do not contain the expected 29 OOF cases")
    row_for_id = {case_id: row for row, case_id in enumerate(ids)}
    ix = row_indices(data, ids)
    groups, truth = data["groups"][ix], data["y"][ix]
    invalid_train_ix = np.asarray([i for i in np.flatnonzero(data["split"] == "train")
                                   if data["labels"][data["ids"][i]] != "valid_physics_case"], dtype=int)
    invalid_ids = data["ids"][invalid_train_ix].tolist()
    label_counts = invalid_label_counts(data, invalid_ids)
    if len(invalid_ids) != 8 or {group: int(np.sum(data["groups"][invalid_train_ix] == group)) for group in (1, 2)} != {1: 6, 2: 2}:
        raise ValueError("Invalid-row counts differ from the matched-group protocol")

    draws_per_fold = []
    for fold in folds:
        draws = []
        for draw_index, seed in enumerate(MATCH_SEEDS):
            selection_seed = seed + fold["fold"] * 100
            training_ids = matched_training_ids(data, fold, selection_seed)
            fit_ix = row_indices(data, training_ids)
            valid_fit_ix = row_indices(data, fold["policies"]["valid_physics_train_only"]["training_case_ids"])
            if len(fit_ix) != len(valid_fit_ix):
                raise ValueError("Matched-N training sample differs in size from valid-only reference")
            if {group: int(np.sum(data["groups"][fit_ix] == group)) for group in (1, 2)} != {
                    group: int(np.sum(data["groups"][valid_fit_ix] == group)) for group in (1, 2)}:
                raise ValueError("Matched-N training group counts differ from valid-only reference")
            draws.append({"draw": draw_index + 1, "selection_seed": selection_seed,
                          "training_case_ids": training_ids, "training_count": len(training_ids),
                          "training_group_counts": {"Parameter 1": int(np.sum(data["groups"][fit_ix] == 1)),
                                                    "Parameter 2": int(np.sum(data["groups"][fit_ix] == 2))},
                          "invalid_count_by_group": {"Parameter 1": 6, "Parameter 2": 2}})
        draws_per_fold.append(draws)

    protocol = {
        "status": "prepared_wp2_invalid_row_matched_n_screen",
        "purpose": "Separate inclusion of invalid training rows from the eight-row sample-count difference in the train-role CV.",
        "source_hashes": {"data": sha256_file(DATA_PATH), "labels": sha256_file(LABEL_PATH),
                          "reference_protocol": sha256_file(reference_protocol_path),
                          "reference_summary": sha256_file(reference_summary_path),
                          "reference_predictions": sha256_file(reference_predictions_path)},
        "scope": {"original_role_used": "train only", "scored_cases": 29,
                  "calibration_or_test_rows_used": False, "invalid_cases_scored": 0,
                  "fresh_physical_solver_calls": 0},
        "matched_design": {"fold_count": len(folds), "subset_draws_per_fold": len(MATCH_SEEDS),
                           "model_seeds": list(SEEDS), "members": MEMBERS, "epochs": EPOCHS,
                           "parameter_group_counts_match_valid_only": True,
                           "training_size_matches_valid_only": True,
                           "all_eight_invalid_train_rows_included_per_fit": True,
                           "invalid_train_rows_by_group": {"Parameter 1": 6, "Parameter 2": 2},
                           "invalid_train_label_counts": label_counts,
                           "target_note": "The eight finite archived target rows span heterogeneous non-valid statuses; this screen tests their combined inclusion and does not isolate status-specific effects."},
        "training_draws": draws_per_fold,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)

    predictions = np.full((len(MATCH_SEEDS), len(SEEDS), len(ids), data["y"].shape[1]), np.nan)
    started = time.monotonic()
    checkpoints: dict[str, str] = {}
    for fold_index, fold in enumerate(folds):
        val_ids = fold["validation_case_ids"]
        val_ix = row_indices(data, val_ids)
        positions = np.asarray([row_for_id[case_id] for case_id in val_ids], dtype=int)
        for draw_index, draw in enumerate(draws_per_fold[fold_index]):
            fit_ix = row_indices(data, draw["training_case_ids"])
            for seed_index, seed in enumerate(SEEDS):
                model = LearningEnsemble(members=MEMBERS, epochs=EPOCHS, seed=seed)
                model.fit(data["x"][fit_ix], data["y"][fit_ix], draw["training_case_ids"])
                member_predictions = model.predict_members(data["x"][val_ix])
                relative = Path("checkpoints") / f"draw_{draw_index + 1:02d}" / f"fold_{fold['fold']:02d}_seed_{seed}.pt"
                checkpoint = output / relative
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                model.save(checkpoint)
                replay = LearningEnsemble.load(checkpoint).predict_members(data["x"][val_ix])
                if not np.array_equal(replay, member_predictions):
                    raise RuntimeError(f"Checkpoint replay mismatch: {relative.as_posix()}")
                predictions[draw_index, seed_index, positions] = member_predictions.mean(axis=0)
                checkpoints[relative.as_posix()] = sha256_file(checkpoint)
    if not np.isfinite(predictions).all():
        raise RuntimeError("Matched-N predictions are incomplete")
    with (output / "predictions.npz").open("xb") as handle:
        np.savez_compressed(handle, case_ids=np.asarray(ids, dtype="U64"), parameter_group=groups,
                            fold=reference["fold"], truth=truth, invalid_case_ids=np.asarray(invalid_ids, dtype="U64"),
                            mixed_predictions=predictions, match_seeds=np.asarray(MATCH_SEEDS),
                            model_seeds=np.asarray(SEEDS))
    valid_only = reference["mlp_by_policy_seed"][1]
    summary = {
        "status": "completed_wp2_invalid_row_matched_n_screen",
        "interpretation": "Matched-size retrospective screen; it isolates invalid-row replacement more closely but does not establish new-design validity or reliability.",
        "scored_case_count": len(ids), "valid_scored_by_group": {"Parameter 1": int(np.sum(groups == 1)),
                                                                  "Parameter 2": int(np.sum(groups == 2))},
        "matched_subset_draws_per_fold": len(MATCH_SEEDS), "model_seed_count": len(SEEDS),
        "neural_fit_count": len(folds) * len(MATCH_SEEDS) * len(SEEDS),
        "elapsed_seconds": time.monotonic() - started,
        "training_count_per_fold_matches_valid_only": True,
        "parameter_group_counts_match_valid_only": True,
        "invalid_rows_in_each_mixed_fit": 8,
        "invalid_training_label_counts": label_counts,
        "invalid_targets_finite_in_source_snapshot": True,
        "matched_n_metrics": summarize(predictions, truth, groups, data["targets"]),
        "valid_only_reference_metrics": summarize(valid_only, truth, groups, data["targets"]),
        "fresh_physical_solver_calls": 0, "calibration_or_test_rows_used": False,
        "invalid_cases_scored": 0, "checkpoint_sha256": checkpoints,
        "artifact_sha256": {path.relative_to(output).as_posix(): sha256_file(path)
                            for path in sorted(output.rglob("*")) if path.is_file()},
    }
    write_json(output / "summary.json", summary)
    result = verify(output)
    write_json(output / "verification.json", result)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="Create a new evidence directory; existing paths are refused.")
    group.add_argument("--verify", type=Path, help="Verify a completed evidence directory without training.")
    args = parser.parse_args()
    if args.output is not None:
        result = run(args.output)
    else:
        path = args.verify if args.verify.is_absolute() else ROOT / args.verify
        result = verify(path.resolve())
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

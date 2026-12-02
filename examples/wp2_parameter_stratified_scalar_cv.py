"""Compare WP2 scalar training policies with parameter-stratified train-role OOF."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from SciML.models.v12.learning_ensemble import LearningEnsemble

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/scalar63.npz"
LABEL_PATH = ROOT / "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json"
DEFAULT_OUTPUT = "evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1"
SEEDS = (701, 702, 703)
MEMBERS, EPOCHS, RIDGE_ALPHA, FOLD_SEED = 3, 300, 1.0, 20261201
POLICIES = ("all_train_rows", "valid_physics_train_only")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")


def read_inputs() -> dict[str, Any]:
    with np.load(DATA_PATH, allow_pickle=False) as archive:
        d = {name: archive[name].copy() for name in archive.files}
    labels_doc = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
    labels = {row["case_id"]: row["failure_label"] for row in labels_doc["all_case_labels"]}
    ids, x, y, split = d["case_ids"].astype(str), np.asarray(d["x"], float), np.asarray(d["y"], float), d["split"].astype(str)
    if len(set(ids.tolist())) != 63 or set(ids.tolist()) != set(labels):
        raise ValueError("Scalar cases and reconciled labels are not a one-to-one join")
    if x.shape != (63, 7) or y.shape != (63, 6) or split.shape != (63,) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Scalar snapshot failed its finite-value or shape contract")
    material_flags = x[:, 5:7]
    if not np.all(np.isin(material_flags, [0.0, 1.0])) or not np.all(material_flags.sum(axis=1) == 1):
        raise ValueError("Expected exactly one parameter-group indicator per row")
    if (labels_doc.get("valid_physics_case_count"), labels_doc.get("invalid_case_count")) != (54, 9):
        raise ValueError("Failure-label audit totals differ from the frozen reconciliation")
    return {"ids": ids, "x": x, "y": y, "split": split,
            "groups": np.where(material_flags[:, 0] == 1, 1, 2),
            "targets": d["target_names"].astype(str).tolist(), "labels": labels,
            "labels_doc": labels_doc}


def make_folds(d: dict[str, Any]) -> list[dict[str, Any]]:
    train = np.flatnonzero(d["split"] == "train")
    valid = np.asarray([i for i in train if d["labels"][d["ids"][i]] == "valid_physics_case"], dtype=int)
    invalid = np.asarray([i for i in train if d["labels"][d["ids"][i]] != "valid_physics_case"], dtype=int)
    p1, p2 = valid[d["groups"][valid] == 1], valid[d["groups"][valid] == 2]
    if (len(train), len(valid), len(invalid), len(p1), len(p2)) != (37, 29, 8, 25, 4):
        raise ValueError("Prepared train-role counts changed; stop and diagnose before fitting")
    rng = np.random.default_rng(FOLD_SEED)
    p1, p2 = p1.copy(), p2.copy()
    rng.shuffle(p1)
    rng.shuffle(p2)
    folds = []
    for k, (p1_fold, p2_fold) in enumerate(zip(np.array_split(p1, 4), np.array_split(p2, 4), strict=True), 1):
        val = np.sort(np.concatenate([p1_fold, p2_fold]))
        if len(p2_fold) != 1:
            raise ValueError("Each fold must hold out exactly one valid Parameter 2 case")
        record: dict[str, Any] = {
            "fold": k, "validation_case_ids": d["ids"][val].tolist(),
            "validation_group_counts": {"Parameter 1": int(np.sum(d["groups"][val] == 1)),
                                        "Parameter 2": int(np.sum(d["groups"][val] == 2))},
            "policies": {},
        }
        for policy in POLICIES:
            candidates = train if policy == "all_train_rows" else valid
            val_set = set(val.tolist())
            fit = np.asarray([i for i in candidates if i not in val_set], dtype=int)
            if set(fit.tolist()) & val_set:
                raise ValueError("Validation and fitting rows overlap")
            record["policies"][policy] = {
                "training_case_ids": d["ids"][fit].tolist(), "training_count": int(len(fit)),
                "training_group_counts": {"Parameter 1": int(np.sum(d["groups"][fit] == 1)),
                                          "Parameter 2": int(np.sum(d["groups"][fit] == 2)),
                                          "invalid_physics_rows": int(sum(d["labels"][d["ids"][i]] != "valid_physics_case" for i in fit))},
            }
        folds.append(record)
    return folds


def row_indices(d: dict[str, Any], ids: list[str]) -> np.ndarray:
    lookup = {case_id: index for index, case_id in enumerate(d["ids"])}
    return np.asarray([lookup[case_id] for case_id in ids], dtype=int)


def ridge_predict(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    xs, ys = StandardScaler().fit(x), StandardScaler().fit(y)
    model = Ridge(alpha=RIDGE_ALPHA).fit(xs.transform(x), ys.transform(y))
    return ys.inverse_transform(model.predict(xs.transform(query)))


def metric_arrays(prediction: np.ndarray, truth: np.ndarray) -> dict[str, list[float]]:
    error = np.asarray(prediction, float) - np.asarray(truth, float)
    return {"rmse": np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
            "mae": np.mean(np.abs(error), axis=0).tolist()}


def summarize(method_predictions: dict[str, np.ndarray], truth: np.ndarray,
              groups: np.ndarray, targets: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    partitions = {"all_valid_oof": np.ones(len(groups), dtype=bool),
                  "Parameter 1": groups == 1, "Parameter 2": groups == 2}
    for partition, mask in partitions.items():
        result[partition] = {}
        for name, predictions in method_predictions.items():
            by_seed = predictions if predictions.ndim == 3 else predictions[None, ...]
            per_seed = [metric_arrays(pred[mask], truth[mask]) for pred in by_seed]
            result[partition][name] = {}
            for metric_name in ("rmse", "mae"):
                matrix = np.asarray([score[metric_name] for score in per_seed], dtype=float)
                mean, sd = matrix.mean(axis=0), (matrix.std(axis=0, ddof=1) if len(matrix) > 1 else np.zeros(len(targets)))
                result[partition][name][metric_name] = {
                    target: {"mean": float(mean[i]), "seed_sd": float(sd[i]),
                             "values_by_seed": matrix[:, i].tolist()}
                    for i, target in enumerate(targets)
                }
    return result


def protocol(d: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    train_ids = d["ids"][d["split"] == "train"].tolist()
    return {
        "status": "prepared_wp2_parameter_stratified_train_role_cv",
        "purpose": "Compare all-row and valid-only scalar fitting policies without using calibration/test rows.",
        "data": {"path": DATA_PATH.relative_to(ROOT).as_posix(), "sha256": sha256_file(DATA_PATH),
                 "label_audit_path": LABEL_PATH.relative_to(ROOT).as_posix(),
                 "label_audit_sha256": sha256_file(LABEL_PATH), "case_count": 63,
                 "train_role_case_count": 37,
                 "train_role_case_ids_sha256": hashlib.sha256("\n".join(sorted(train_ids)).encode()).hexdigest()},
        "evaluation_scope": {"source_role": "original train partition only",
                             "scored_cases": "29 reconciled valid-physics train-role cases",
                             "invalid_rows_scored": False, "calibration_rows_used": False,
                             "test_rows_used": False, "fresh_physical_solver_calls": 0},
        "targets": {"formal_wp2": d["targets"][:5], "auxiliary": d["targets"][5],
                    "auxiliary_note": "Retained for parity with the earlier valid-subset audit; algebraically related to COP."},
        "folding": {"method": "four-fold, deterministic, stratified by report-facing parameter group",
                    "seed": FOLD_SEED,
                    "stratification_rule": "one valid Parameter 2 case and six or seven valid Parameter 1 cases per fold",
                    "folds": folds},
        "policies": {"all_train_rows": "All original train-role rows except the valid validation fold.",
                     "valid_physics_train_only": "Only reconciled valid train-role rows outside the validation fold."},
        "neural": {"class": "LearningEnsemble", "architecture": "7 -> 32 -> 32 -> 6",
                   "members": MEMBERS, "epochs": EPOCHS, "seeds": list(SEEDS),
                   "optimizer": "AdamW(lr=0.002, weight_decay=0.0001), gradient norm clip 10",
                   "scalers": "Separate input/output StandardScaler fitted on each fitting subset"},
        "linear_baseline": {"model": "Ridge", "alpha": RIDGE_ALPHA,
                            "scalers": "Separate input/output StandardScaler fitted on each fitting subset"},
    }


def verify(output: Path) -> dict[str, Any]:
    d = read_inputs()
    ppath, spath, npzpath = output / "protocol.json", output / "summary.json", output / "predictions.npz"
    p, s = json.loads(ppath.read_text(encoding="utf-8")), json.loads(spath.read_text(encoding="utf-8"))
    if p["data"]["sha256"] != sha256_file(DATA_PATH) or p["data"]["label_audit_sha256"] != sha256_file(LABEL_PATH):
        raise ValueError("Source data or reconciled-label hash mismatch")
    if p.get("status") != "prepared_wp2_parameter_stratified_train_role_cv":
        raise ValueError("Unexpected protocol status")
    folds = p["folding"]["folds"]
    train_ids = set(d["ids"][d["split"] == "train"].tolist())
    expected_valid = {case_id for case_id in train_ids if d["labels"][case_id] == "valid_physics_case"}
    seen: set[str] = set()
    for fold in folds:
        val = set(fold["validation_case_ids"])
        if seen & val or not val.issubset(expected_valid):
            raise ValueError("OOF validation folds overlap or include a non-valid/non-train case")
        seen |= val
        for policy in POLICIES:
            fit_ids = set(fold["policies"][policy]["training_case_ids"])
            if not fit_ids.issubset(train_ids) or fit_ids & val:
                raise ValueError(f"Training IDs violate the original split for {policy}")
            if policy == "valid_physics_train_only" and any(d["labels"][case_id] != "valid_physics_case" for case_id in fit_ids):
                raise ValueError("Invalid row entered the valid-only fit")
    if seen != expected_valid:
        raise ValueError("OOF does not cover each valid train-role case exactly once")

    with np.load(npzpath, allow_pickle=False) as archive:
        a = {name: archive[name].copy() for name in archive.files}
    ids = a["case_ids"].astype(str).tolist()
    if set(ids) != expected_valid or len(ids) != len(expected_valid):
        raise ValueError("Saved predictions include rows outside the valid train-role cohort")
    ix = row_indices(d, ids)
    if not np.array_equal(a["truth"], d["y"][ix]) or not np.array_equal(a["parameter_group"], d["groups"][ix]):
        raise ValueError("Saved truth/group arrays differ from the source train-role rows")
    fold_lookup = {case_id: fold["fold"] for fold in folds for case_id in fold["validation_case_ids"]}
    if not np.array_equal(a["fold"], np.asarray([fold_lookup[case_id] for case_id in ids])):
        raise ValueError("Saved fold assignments differ from the protocol")

    exact_replays = 0
    for fold in folds:
        val_ids = fold["validation_case_ids"]
        val_ix = row_indices(d, val_ids)
        positions = np.asarray([ids.index(case_id) for case_id in val_ids], dtype=int)
        for policy_index, policy in enumerate(POLICIES):
            fit_ix = row_indices(d, fold["policies"][policy]["training_case_ids"])
            expected_ridge = ridge_predict(d["x"][fit_ix], d["y"][fit_ix], d["x"][val_ix])
            if not np.array_equal(expected_ridge, a["ridge_by_policy"][policy_index, positions]):
                raise ValueError(f"Ridge replay mismatch in {policy}, fold {fold['fold']}")
            expected_mean = np.broadcast_to(d["y"][fit_ix].mean(axis=0), expected_ridge.shape)
            if not np.array_equal(expected_mean, a["train_mean_by_policy"][policy_index, positions]):
                raise ValueError(f"Train-mean replay mismatch in {policy}, fold {fold['fold']}")
            for seed_index, seed in enumerate(SEEDS):
                rel = Path("checkpoints") / policy / f"fold_{fold['fold']:02d}_seed_{seed}.pt"
                model = LearningEnsemble.load(output / rel)
                if list(model.training_ids) != fold["policies"][policy]["training_case_ids"]:
                    raise ValueError(f"Saved checkpoint has wrong training IDs: {rel}")
                replay = model.predict_members(d["x"][val_ix]).mean(axis=0)
                saved = a["mlp_by_policy_seed"][policy_index, seed_index, positions]
                if not np.array_equal(replay, saved):
                    raise ValueError(f"MLP checkpoint replay mismatch: {rel}")
                exact_replays += 1

    methods = {}
    for i, policy in enumerate(POLICIES):
        methods[f"{policy}/mlp_ensemble"] = a["mlp_by_policy_seed"][i]
        methods[f"{policy}/ridge"] = a["ridge_by_policy"][i]
        methods[f"{policy}/train_mean"] = a["train_mean_by_policy"][i]
    metrics = summarize(methods, a["truth"], a["parameter_group"], d["targets"])
    if metrics != s["metrics"]:
        raise ValueError("Independently recomputed metrics differ from summary.json")
    return {"status": "verified_wp2_parameter_stratified_train_role_cv",
            "protocol_sha256": sha256_file(ppath), "summary_sha256": sha256_file(spath),
            "prediction_bundle_sha256": sha256_file(npzpath), "data_sha256": sha256_file(DATA_PATH),
            "label_audit_sha256": sha256_file(LABEL_PATH),
            "training_ids_confined_to_original_train_role": True,
            "valid_train_cases_scored_once": len(expected_valid), "invalid_cases_scored": 0,
            "checkpoint_replays_exact": exact_replays == len(folds) * len(POLICIES) * len(SEEDS),
            "exact_checkpoint_replay_count": exact_replays,
            "ridge_and_mean_baselines_recomputed": True,
            "metrics_recomputed_from_oof_predictions": True,
            "calibration_or_test_rows_used": False, "fresh_training_calls": 0,
            "fresh_physical_solver_calls": 0}


def run(output: Path) -> dict[str, Any]:
    output = output if output.is_absolute() else ROOT / output
    output = output.resolve()
    evidence_root = (ROOT / "evidence/local_studies").resolve()
    if not output.is_relative_to(evidence_root) or output == evidence_root:
        raise ValueError("Output must be a new directory below evidence/local_studies")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing study: {output}")
    d = read_inputs()
    folds = make_folds(d)
    p = protocol(d, folds)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", p)
    train_ix = np.flatnonzero(d["split"] == "train")
    valid_ix = np.asarray([i for i in train_ix if d["labels"][d["ids"][i]] == "valid_physics_case"], dtype=int)
    ids = sorted(d["ids"][valid_ix].tolist())
    scored_ix = row_indices(d, ids)
    groups, truth = d["groups"][scored_ix], d["y"][scored_ix]
    fold_for_id = {case_id: f["fold"] for f in folds for case_id in f["validation_case_ids"]}
    fold_values = np.asarray([fold_for_id[case_id] for case_id in ids], dtype=int)
    neural = np.full((len(POLICIES), len(SEEDS), len(ids), d["y"].shape[1]), np.nan)
    ridge = np.full((len(POLICIES), len(ids), d["y"].shape[1]), np.nan)
    mean = np.full_like(ridge, np.nan)
    started = time.monotonic()
    for fold in folds:
        val_ids = fold["validation_case_ids"]
        val_ix = row_indices(d, val_ids)
        positions = np.asarray([ids.index(case_id) for case_id in val_ids], dtype=int)
        for policy_index, policy in enumerate(POLICIES):
            fit_ix = row_indices(d, fold["policies"][policy]["training_case_ids"])
            ridge[policy_index, positions] = ridge_predict(d["x"][fit_ix], d["y"][fit_ix], d["x"][val_ix])
            mean[policy_index, positions] = np.broadcast_to(d["y"][fit_ix].mean(axis=0), (len(val_ix), d["y"].shape[1]))
            for seed_index, seed in enumerate(SEEDS):
                model = LearningEnsemble(members=MEMBERS, epochs=EPOCHS, seed=seed)
                model.fit(d["x"][fit_ix], d["y"][fit_ix], d["ids"][fit_ix].tolist())
                member_predictions = model.predict_members(d["x"][val_ix])
                rel = Path("checkpoints") / policy / f"fold_{fold['fold']:02d}_seed_{seed}.pt"
                checkpoint = output / rel
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                model.save(checkpoint)
                replay = LearningEnsemble.load(checkpoint).predict_members(d["x"][val_ix])
                if not np.array_equal(replay, member_predictions):
                    raise RuntimeError(f"Checkpoint replay mismatch: {rel.as_posix()}")
                neural[policy_index, seed_index, positions] = member_predictions.mean(axis=0)
    if not np.isfinite(neural).all() or not np.isfinite(ridge).all() or not np.isfinite(mean).all():
        raise RuntimeError("At least one OOF prediction was not populated")
    with (output / "predictions.npz").open("xb") as handle:
        np.savez_compressed(handle, case_ids=np.asarray(ids, dtype="U64"), parameter_group=groups,
                            fold=fold_values, truth=truth, mlp_by_policy_seed=neural,
                            ridge_by_policy=ridge, train_mean_by_policy=mean,
                            policy_names=np.asarray(POLICIES, dtype="U32"), seeds=np.asarray(SEEDS))
    methods = {}
    for i, policy in enumerate(POLICIES):
        methods[f"{policy}/mlp_ensemble"] = neural[i]
        methods[f"{policy}/ridge"] = ridge[i]
        methods[f"{policy}/train_mean"] = mean[i]
    summary = {
        "status": "completed_wp2_parameter_stratified_train_role_cv",
        "interpretation": "Internal out-of-fold comparison within the original training role; not independent confirmation or unseen-material validation.",
        "case_counts": {"source_total": 63, "train_role_total": 37, "valid_train_scored": 29,
                        "invalid_train_rows_available_to_all_rows_policy": 8,
                        "valid_scored_by_group": {"Parameter 1": int(np.sum(groups == 1)),
                                                  "Parameter 2": int(np.sum(groups == 2))}},
        "fold_count": len(folds), "seeds": list(SEEDS), "members_per_ensemble": MEMBERS,
        "epochs_per_member": EPOCHS, "neural_fit_count": len(folds) * len(SEEDS) * len(POLICIES),
        "ridge_fit_count": len(folds) * len(POLICIES), "elapsed_seconds": time.monotonic() - started,
        "metrics": summarize(methods, truth, groups, d["targets"]),
        "auxiliary_target_note": "The sixth target is retained to match the earlier valid-subset audit; it is algebraically related to COP.",
        "calibration_or_test_rows_used": False, "invalid_cases_scored": 0,
        "fresh_physical_solver_calls": 0,
    }
    summary["artifact_sha256"] = {
        path.relative_to(output).as_posix(): sha256_file(path)
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    write_json(output / "summary.json", summary)
    verification = verify(output)
    write_json(output / "verification.json", verification)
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

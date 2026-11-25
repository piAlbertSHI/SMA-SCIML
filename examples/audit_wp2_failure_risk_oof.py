"""Run a leakage-safe failure-risk diagnostic on reconciled scalar labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_LABELS = ROOT / "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json"
DEFAULT_SNAPSHOT = ROOT / "data/scalar63.npz"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_failure_risk_oof_20261126"
FEATURES = ("radius_m", "thickness_m", "pressure_Pa", "flush_volume_target_ratio", "exchange_duration_s", "material_recA", "material_recAs")


def _metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, object]:
    prediction = probability >= 0.5
    result: dict[str, object] = {
        "case_count": int(len(y_true)),
        "positive_count": int(y_true.sum()),
        "negative_count": int((1 - y_true).sum()),
        "threshold": 0.5,
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=[0, 1]).tolist(),
    }
    if len(np.unique(y_true)) < 2:
        result["metrics_available"] = False
        result["reason"] = "role does not contain both classes"
        return result
    result.update({
        "metrics_available": True,
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "brier": float(brier_score_loss(y_true, probability)),
        "probability_min": float(probability.min()),
        "probability_max": float(probability.max()),
    })
    return result


def _load_labels(labels_path: Path, snapshot_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    labels_report = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = {str(row["case_id"]): row for row in labels_report["all_case_labels"]}
    with np.load(snapshot_path, allow_pickle=False) as loaded:
        case_ids = loaded["case_ids"].astype(str)
        split = loaded["split"].astype(str)
        feature_names = loaded["feature_names"].astype(str).tolist()
        if feature_names != list(FEATURES):
            raise ValueError(f"unexpected scalar feature order: {feature_names}")
        x = loaded["x"].astype(np.float64)
    if set(case_ids) != set(labels):
        raise ValueError("scalar and reconciled label IDs differ")
    y = np.asarray([int(labels[case_id]["failure_label"] != "valid_physics_case") for case_id in case_ids], dtype=np.int64)
    return x, y, split, case_ids, labels_report


def run(labels_path: Path = DEFAULT_LABELS, snapshot_path: Path = DEFAULT_SNAPSHOT, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    labels_path = Path(labels_path).resolve()
    snapshot_path = Path(snapshot_path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new WP2 failure-risk audit directory")
    x, y, split, case_ids, labels_report = _load_labels(labels_path, snapshot_path)
    train = split == "train"
    calibration = split == "calibration"
    test = split == "test"
    if y[train].sum() < 2 or (1 - y[train]).sum() < 2:
        raise ValueError("training role lacks both classes for stratified OOF")
    fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261126)
    oof_probability = np.full(train.sum(), np.nan, dtype=np.float64)
    fold_rows = []
    train_x = x[train]
    train_y = y[train]
    for fold_index, (fit_index, held_index) in enumerate(fold.split(train_x, train_y), start=1):
        model = Pipeline([
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=20261126)),
        ])
        model.fit(train_x[fit_index], train_y[fit_index])
        probability = model.predict_proba(train_x[held_index])[:, 1]
        oof_probability[held_index] = probability
        fold_rows.append({"fold": fold_index, **_metrics(train_y[held_index], probability)})
    if not np.isfinite(oof_probability).all():
        raise ValueError("OOF probabilities are incomplete")
    frozen_model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=20261126)),
    ])
    frozen_model.fit(train_x, train_y)
    role_metrics = {"train_oof": _metrics(train_y, oof_probability)}
    for name, mask in (("calibration", calibration), ("test", test)):
        probability = frozen_model.predict_proba(x[mask])[:, 1]
        role_metrics[name] = _metrics(y[mask], probability)
        role_metrics[name]["case_ids"] = case_ids[mask].tolist()
        role_metrics[name]["probabilities"] = [float(value) for value in probability]
    report = {
        "status": "completed_wp2_failure_risk_oof_audit",
        "snapshot": "data/scalar63.npz",
        "snapshot_sha256": sha(snapshot_path),
        "labels": str(labels_path.relative_to(ROOT)).replace("\\", "/"),
        "labels_sha256": sha(labels_path),
        "feature_names": list(FEATURES),
        "case_count": int(len(y)),
        "class_counts": {"valid_physics_case": int((y == 0).sum()), "invalid_or_failure": int((y == 1).sum())},
        "split_class_counts": {
            name: {"valid": int(((y == 0) & mask).sum()), "invalid": int(((y == 1) & mask).sum()), "case_count": int(mask.sum())}
            for name, mask in (("train", train), ("calibration", calibration), ("test", test))
        },
        "model": "StandardScaler + class-balanced LogisticRegression, fit inside each fold",
        "folds": fold_rows,
        "role_metrics": role_metrics,
        "acceptance": {
            "passed": False,
            "reason": "The calibration role contains no invalid cases, and the labels are reconciled source-status labels rather than an independent failure experiment. This is a leakage-safe ranking diagnostic only.",
            "new_design_acceptance_authorized": False,
        },
        "label_reconciliation_status": labels_report["status"],
        "fresh_training_calls": 6,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "oof_roc_auc": report["role_metrics"]["train_oof"].get("roc_auc"),
        "oof_average_precision": report["role_metrics"]["train_oof"].get("average_precision"),
        "calibration_both_classes": report["role_metrics"]["calibration"]["metrics_available"],
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    report = json.loads((Path(output).resolve() / "audit.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_wp2_failure_risk_oof_audit":
        raise ValueError("unexpected WP2 risk audit status")
    if report["fresh_training_calls"] != 6 or report["fresh_solver_calls"] != 0:
        raise ValueError("unexpected WP2 risk audit computation count")
    if report["acceptance"]["passed"] or report["acceptance"]["new_design_acceptance_authorized"]:
        raise ValueError("risk audit cannot authorize acceptance")
    if report["role_metrics"]["calibration"]["metrics_available"]:
        raise ValueError("calibration role unexpectedly contains both classes")
    return {
        "status": "verified_wp2_failure_risk_oof_audit",
        "oof_roc_auc": report["role_metrics"]["train_oof"].get("roc_auc"),
        "calibration_both_classes": report["role_metrics"]["calibration"]["metrics_available"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.labels, args.snapshot, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

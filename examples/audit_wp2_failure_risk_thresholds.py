"""Audit fixed high-recall thresholds for the existing WP2 risk diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .audit_wp2_failure_risk_oof import DEFAULT_LABELS, DEFAULT_SNAPSHOT, FEATURES, _load_labels
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.50)
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_failure_risk_thresholds_20261126"


def _model() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            solver="lbfgs",
            random_state=20261126,
        )),
    ])


def _threshold_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, object]:
    predicted = probability >= threshold
    positive = y_true == 1
    negative = y_true == 0
    true_positive = int(np.sum(predicted & positive))
    false_negative = int(np.sum(~predicted & positive))
    false_positive = int(np.sum(predicted & negative))
    true_negative = int(np.sum(~predicted & negative))
    return {
        "threshold": threshold,
        "case_count": int(len(y_true)),
        "positive_count": int(positive.sum()),
        "negative_count": int(negative.sum()),
        "true_positive": true_positive,
        "false_negative": false_negative,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "sensitivity": float(true_positive / positive.sum()) if positive.any() else None,
        "specificity": float(true_negative / negative.sum()) if negative.any() else None,
        "valid_case_rejection_rate": float(false_positive / negative.sum()) if negative.any() else None,
    }


def _oof_probability(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261126)
    probability = np.full(len(y), np.nan, dtype=np.float64)
    for fit_index, held_index in fold.split(x, y):
        model = _model()
        model.fit(x[fit_index], y[fit_index])
        probability[held_index] = model.predict_proba(x[held_index])[:, 1]
    if not np.isfinite(probability).all():
        raise ValueError("OOF probabilities are incomplete")
    return probability


def run(
    labels_path: Path = DEFAULT_LABELS,
    snapshot_path: Path = DEFAULT_SNAPSHOT,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, object]:
    labels_path = Path(labels_path).resolve()
    snapshot_path = Path(snapshot_path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new WP2 threshold audit directory")
    x, y, split, case_ids, labels_report = _load_labels(labels_path, snapshot_path)
    train = split == "train"
    calibration = split == "calibration"
    test = split == "test"
    train_x = x[train]
    train_y = y[train]
    oof = _oof_probability(train_x, train_y)
    frozen = _model()
    frozen.fit(train_x, train_y)
    role_probability = {
        "calibration": frozen.predict_proba(x[calibration])[:, 1],
        "test": frozen.predict_proba(x[test])[:, 1],
    }
    threshold_rows = []
    for threshold in THRESHOLDS:
        threshold_rows.append({
            "threshold": threshold,
            "train_oof": _threshold_metrics(train_y, oof, threshold),
            "calibration": _threshold_metrics(y[calibration], role_probability["calibration"], threshold),
            "test": _threshold_metrics(y[test], role_probability["test"], threshold),
        })
    eligible = [row["threshold"] for row in threshold_rows if row["train_oof"]["sensitivity"] == 1.0]
    if not eligible:
        raise ValueError("the fixed threshold grid has no train-OOF full-recall threshold")
    selected_threshold = min(eligible)
    selected = next(row for row in threshold_rows if row["threshold"] == selected_threshold)
    report = {
        "status": "completed_wp2_failure_risk_threshold_audit",
        "snapshot": "data/scalar63.npz",
        "snapshot_sha256": sha(snapshot_path),
        "labels": str(labels_path.relative_to(ROOT)).replace("\\", "/"),
        "labels_sha256": sha(labels_path),
        "feature_names": list(FEATURES),
        "threshold_grid": list(THRESHOLDS),
        "selection_rule": "smallest fixed threshold with 100% train-OOF invalid-case sensitivity",
        "selected_threshold": selected_threshold,
        "selected_row": selected,
        "rows": threshold_rows,
        "case_ids": {
            "calibration": case_ids[calibration].tolist(),
            "test": case_ids[test].tolist(),
        },
        "acceptance": {
            "passed": False,
            "new_design_acceptance_authorized": False,
            "reason": "The calibration partition has no invalid cases and the test partition has one invalid case. Threshold selection is a descriptive high-recall policy diagnostic, not an independent reliability or new-design acceptance result.",
        },
        "label_reconciliation_status": labels_report["status"],
        "fresh_training_calls": 6,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "selected_threshold": selected_threshold,
        "train_oof_sensitivity": selected["train_oof"]["sensitivity"],
        "test_sensitivity": selected["test"]["sensitivity"],
        "test_valid_rejection_rate": selected["test"]["valid_case_rejection_rate"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    report = json.loads((Path(output).resolve() / "audit.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_wp2_failure_risk_threshold_audit":
        raise ValueError("unexpected WP2 threshold audit status")
    if report["acceptance"]["passed"] or report["acceptance"]["new_design_acceptance_authorized"]:
        raise ValueError("threshold audit cannot authorize acceptance")
    if report["selected_row"]["train_oof"]["sensitivity"] != 1.0:
        raise ValueError("selected threshold does not preserve train-OOF full recall")
    if report["fresh_solver_calls"] != 0:
        raise ValueError("threshold audit recorded a solver call")
    return {
        "status": "verified_wp2_failure_risk_threshold_audit",
        "selected_threshold": report["selected_threshold"],
        "test_sensitivity": report["selected_row"]["test"]["sensitivity"],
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

"""Compare scalar training with and without reconciled invalid rows.

The comparison uses the same network, seeds and update budget for two fixed
policies. It evaluates only the physics-valid portion of the historical test
split and keeps the one invalid test row outside the performance metric.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, write
from SciML.models.v12.learning_ensemble import LearningEnsemble
from SciML.models.v12.multistep_historical import sha


DEFAULT_LABELS = ROOT / "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_valid_subset_training_20261125"
SEEDS = (701, 702, 703)
EPOCHS = 300
MEMBERS = 3


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> list[float]:
    return np.sqrt(np.mean(np.square(prediction - truth), axis=0)).tolist()


def run(output: Path = DEFAULT_OUTPUT, labels_path: Path = DEFAULT_LABELS) -> dict[str, object]:
    output = Path(output).resolve()
    labels_path = Path(labels_path).resolve()
    if output.exists():
        raise FileExistsError("use a new WP2 valid-subset training directory")
    scalar_path = ROOT / "data/scalar63.npz"
    label_report = json.loads(labels_path.read_text(encoding="utf-8"))
    if label_report["status"] != "verified_scalar63_failure_labels_reconciled":
        raise ValueError("failure-label reconciliation is not verified")
    labels = {str(row["case_id"]): str(row["failure_label"]) for row in label_report["all_case_labels"]}
    with np.load(scalar_path, allow_pickle=False) as loaded:
        data = {key: loaded[key].copy() for key in loaded.files}
    case_ids = data["case_ids"].astype(str)
    if set(case_ids) != set(labels):
        raise ValueError("label and scalar case sets differ")
    valid = np.asarray([labels[case_id] == "valid_physics_case" for case_id in case_ids])
    train = data["split"] == "train"
    test = data["split"] == "test"
    valid_test = test & valid
    invalid_test = test & ~valid
    if int(valid_test.sum()) == 0 or int(invalid_test.sum()) == 0:
        raise ValueError("expected both valid and invalid test rows")

    protocol = {
        "status": "written_before_valid_subset_training",
        "source_data": "data/scalar63.npz",
        "source_data_sha256": sha(scalar_path),
        "source_labels": str(labels_path.relative_to(ROOT)).replace("\\", "/"),
        "source_labels_sha256": sha(labels_path),
        "policies": {
            "all_train_rows": "all scalar63 rows in the train split",
            "valid_physics_train_only": "train rows whose reconciled failure_label is valid_physics_case",
        },
        "seeds": list(SEEDS),
        "members": MEMBERS,
        "epochs": EPOCHS,
        "train_case_count_all": int(train.sum()),
        "train_case_count_valid": int((train & valid).sum()),
        "valid_test_case_count": int(valid_test.sum()),
        "invalid_test_case_count": int(invalid_test.sum()),
        "test_selection_used_for_training": False,
        "fresh_solver_calls": 0,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    output.mkdir(parents=True)
    write(output / "protocol.json", protocol)

    reports: dict[str, list[dict[str, object]]] = {name: [] for name in protocol["policies"]}
    started = time.perf_counter()
    for policy, use_valid in (("all_train_rows", False), ("valid_physics_train_only", True)):
        selected_train = train & valid if use_valid else train
        for seed in SEEDS:
            destination = output / policy / f"s{seed}"
            destination.mkdir(parents=True)
            model = LearningEnsemble(members=MEMBERS, epochs=EPOCHS, seed=seed)
            model.fit(data["x"][selected_train], data["y"][selected_train], case_ids[selected_train].tolist())
            members = model.predict_members(data["x"])
            mean = members.mean(axis=0)
            np.savez_compressed(destination / "predictions.npz", mean=mean, members=members)
            model.save(destination / "ensemble.pt")
            report = {
                "policy": policy,
                "seed": seed,
                "train_case_ids": case_ids[selected_train].tolist(),
                "valid_test_rmse": _rmse(mean[valid_test], data["y"][valid_test]),
                "valid_test_member_rmse": [
                    _rmse(member[valid_test], data["y"][valid_test]) for member in members
                ],
                "invalid_test_case_ids": case_ids[invalid_test].tolist(),
                "invalid_test_excluded_from_metrics": True,
                "finite_predictions": bool(np.isfinite(members).all()),
            }
            write(destination / "metrics.json", report)
            reports[policy].append(report)

    targets = data["target_names"].astype(str).tolist()
    aggregate: dict[str, object] = {}
    for policy, rows in reports.items():
        values = np.asarray([row["valid_test_rmse"] for row in rows], dtype=float)
        aggregate[policy] = {
            "mean_valid_test_rmse": values.mean(axis=0).tolist(),
            "sd_valid_test_rmse": values.std(axis=0, ddof=1).tolist(),
            "target_names": targets,
            "values_by_seed": values.tolist(),
        }
    change = np.asarray(aggregate["valid_physics_train_only"]["mean_valid_test_rmse"]) / np.asarray(
        aggregate["all_train_rows"]["mean_valid_test_rmse"]
    ) - 1.0
    summary = {
        "status": "completed_wp2_valid_subset_training_audit",
        "protocol": protocol,
        "aggregate": aggregate,
        "valid_only_change_fraction": {
            target: float(value) for target, value in zip(targets, change)
        },
        "interpretation": "This is a fixed-budget historical comparison. It measures the effect of excluding reconciled invalid training rows and does not establish a new-design reliability guarantee.",
        "fresh_training_calls": len(SEEDS) * len(protocol["policies"]),
        "fresh_solver_calls": 0,
        "elapsed_seconds": float(time.perf_counter() - started),
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "valid_test_case_count": int(valid_test.sum()),
        "invalid_test_case_count": int(invalid_test.sum()),
        "fresh_training_calls": summary["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.labels), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

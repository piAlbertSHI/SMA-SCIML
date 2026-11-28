"""Record and verify the recovered current WP2-WP4 existing-data replay.

The training and integrity audit are performed by the existing v12 entry
points.  This wrapper records the result without copying the external dataset
or embedding its machine-specific absolute path in the curated bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT = ROOT / "evidence/local_studies/wp2_wp4_existing_replay_20261127_r2"
DEFAULT_DATASET = ROOT.parents[1] / "gx101r1/SciML/datasets/v12-learning-existing63-20260910"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_wp4_replay_recovery_20261127_r2"

REQUIRED_RESULT_FILES = (
    "protocol.json",
    "summary.json",
    "wp2.json",
    "wp3.json",
    "wp4.json",
    "wp2_checkpoint.pkl",
    "wp3_checkpoint.pkl",
    "wp4_checkpoint.pkl",
    "wp2_predictions.npz",
    "wp3_predictions.npz",
    "wp4_predictions.npz",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _test_rmse(report: dict[str, object], model: str, targets: list[str]) -> dict[str, float]:
    models = report["models"]
    test = models[model]["test"]
    return {
        target: float(test[target]["model"]["rmse"])
        for target in targets
    }


def _field_test_rmse(report: dict[str, object]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    test = report["evaluations"]["test"]
    for field in ("sma", "htf"):
        result[field] = {}
        for stage in ("2", "4"):
            result[field][stage] = float(test[field][stage]["vs_stage_mean"]["model"]["rmse"])
    return result


def run(
    output: Path = DEFAULT_OUTPUT,
    result_root: Path = DEFAULT_RESULT,
    dataset_root: Path = DEFAULT_DATASET,
) -> dict[str, object]:
    output = Path(output).resolve()
    result_root = Path(result_root).resolve()
    dataset_root = Path(dataset_root).resolve()
    if output.exists():
        raise FileExistsError("Use a new WP2-WP4 replay-recovery evidence directory")
    missing = [name for name in REQUIRED_RESULT_FILES if not (result_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Recovered replay is missing result files: {missing}")
    audit_root = result_root / "audit_replay"
    audit = read_json(audit_root / "audit.json")
    summary = read_json(result_root / "summary.json")
    protocol = read_json(result_root / "protocol.json")
    wp2 = read_json(result_root / "wp2.json")
    wp3 = read_json(result_root / "wp3.json")
    wp4 = read_json(result_root / "wp4.json")
    if audit.get("status") != "passed_learning_integrity_audit":
        raise ValueError("Current WP2-WP4 integrity audit did not pass")
    if not audit.get("learning_workflow_verified") or not summary.get("all_checkpoint_roundtrips_exact"):
        raise ValueError("Current WP2-WP4 replay did not verify checkpoint round trips")
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"External dataset root is unavailable: {dataset_root}")
    result_files = {name: sha(result_root / name) for name in REQUIRED_RESULT_FILES}
    report = {
        "status": "passed_learning_integrity_audit",
        "scope": "current v12 WP2-WP4 existing-data replay",
        "result_root_relative": result_root.relative_to(ROOT).as_posix(),
        "dataset_root_relative": Path("../../gx101r1/SciML/datasets/v12-learning-existing63-20260910").as_posix(),
        "dataset_source_content_sha256": audit["dataset_source_content_sha256"],
        "dataset_artifact_manifest_sha256": sha(dataset_root / "artifact_manifest.json"),
        "experiment_summary_sha256": sha(result_root / "summary.json"),
        "integrity_audit_sha256": sha(audit_root / "audit.json"),
        "result_files_sha256": result_files,
        "case_count": int(summary["case_count"]),
        "split_sizes": summary["split_sizes"],
        "observed_transition_count": int(summary["observed_transition_count"]),
        "operator_stage_count": int(summary["operator_stage_count"]),
        "epochs": int(protocol["epochs"]),
        "seed": int(protocol["seed"]),
        "elapsed_seconds": float(summary["elapsed_seconds"]),
        "checkpoint_roundtrips_exact": bool(summary["all_checkpoint_roundtrips_exact"]),
        "material_counts": audit["material_counts"],
        "test_metrics": {
            "wp2_neural_rmse": _test_rmse(wp2, "neural", ["Qcool_J", "Wpump_J", "COP", "SCP_W_per_kg", "deltaT_hot_cold_max_K"]),
            "wp2_ridge_rmse": _test_rmse(wp2, "ridge", ["Qcool_J", "Wpump_J", "COP", "SCP_W_per_kg", "deltaT_hot_cold_max_K"]),
            "wp3_neural_sma_rmse_by_stage": {
                stage: float(wp3["evaluations"]["test"]["four_stage_vs_stage_mean"][stage]["sma_K"]["model"]["rmse"])
                for stage in ("1", "2", "3", "4")
            },
            "wp4_neural_field_rmse_by_stage": _field_test_rmse(wp4),
        },
        "fresh_training_calls": 1,
        "fresh_inference_calls": 1,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "paper_grade_ready": False,
        "limitations": audit["limitations"],
        "interpretation": (
            "The current v12 replay is verified using the archived dataset copy in the "
            "adjacent gx101r1 workspace. It is a learning-only existing-data result. "
            "The source dataset is not copied into this repository and no physics solver "
            "or new trajectory was run."
        ),
        "source_sha256": sha(Path(__file__)),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "replay.json", report)
    write_json(output / "manifest.json", {"sha256": {"replay.json": sha(output / "replay.json")}})
    return {
        "status": report["status"],
        "case_count": report["case_count"],
        "split_sizes": report["split_sizes"],
        "fresh_training_calls": 1,
        "fresh_solver_calls": 0,
        "checkpoint_roundtrips_exact": report["checkpoint_roundtrips_exact"],
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    report = read_json(output / "replay.json")
    manifest = read_json(output / "manifest.json")
    if report["status"] != "passed_learning_integrity_audit":
        raise ValueError("Unexpected WP2-WP4 replay-recovery status")
    if manifest["sha256"]["replay.json"] != sha(output / "replay.json"):
        raise ValueError("WP2-WP4 replay-recovery manifest mismatch")
    if report["source_sha256"] != sha(Path(__file__)):
        raise ValueError("WP2-WP4 replay-recovery source changed")
    if report["fresh_training_calls"] != 1 or report["fresh_solver_calls"] != 0:
        raise ValueError("Unexpected fresh-computation accounting")
    if not report["checkpoint_roundtrips_exact"] or report["paper_grade_ready"]:
        raise ValueError("Replay recovery gate or scope changed")
    for relative, expected in report["result_files_sha256"].items():
        path = ROOT / report["result_root_relative"] / relative
        if sha(path) != expected:
            raise ValueError(f"Changed replay result artifact: {relative}")
    return {
        "status": "verified_wp2_wp4_replay_recovery",
        "case_count": report["case_count"],
        "split_sizes": report["split_sizes"],
        "fresh_training_calls": 1,
        "fresh_solver_calls": 0,
        "checkpoint_roundtrips_exact": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output, args.result_root, args.dataset_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Audit legacy WP2-WP4 components against the current replay contract.

This is a read-only inventory.  It does not train a model, run inference, or
call a physical solver.  The legacy ``.pt`` checkpoints are recorded as
historical components and are not promoted to the current pickle/NPZ replay
bundle expected by :mod:`SciML.evaluation.audit_learning_existing`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_wp4_archive_components_20261127_r1"
CURRENT_RESULT_ROOT = ROOT / "SciML/results/learning-closed-loop-20260910"
CURRENT_DATASET_ROOT = ROOT / "SciML/datasets/v12-learning-existing63-20260910"

CURRENT_RESULT_FILES = (
    "summary.json",
    "protocol.json",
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
CURRENT_DATASET_FILES = (
    "artifact_manifest.json",
    "case_index.parquet",
    "fields.h5",
    "quality_report.json",
)

LEGACY_COMPONENTS = {
    "wp2": {
        "archive_root": ROOT / "evidence/archive/wp2-strong-r1",
        "checkpoint_root": ROOT / "checkpoints/wp2-strong-r1",
        "checkpoint_glob": "*/ensemble5.pt",
        "expected_payload_files": ("classical.pkl", "ensemble5.pt", "predictions.npz", "raw_targets.pt"),
    },
    "wp3": {
        "archive_root": ROOT / "evidence/archive/wp3-boundary-r2",
        "checkpoint_root": ROOT / "checkpoints/wp3-boundary-r2",
        "checkpoint_glob": "*/model.pt",
        "expected_payload_files": ("model.pt", "predictions.npz"),
    },
    "wp4": {
        "archive_root": ROOT / "evidence/archive/wp4-repeat-s20260912",
        "checkpoint_root": ROOT / "checkpoints/wp4-repeat-s20260912",
        "checkpoint_glob": "*/model.pt",
        "expected_payload_files": ("model.pt", "predictions.npz"),
    },
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _relative_files(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    )


def _summary_hash_check(root: Path) -> dict[str, object]:
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        return {"summary_present": False, "declared_artifacts": 0, "missing": [], "mismatched": []}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    artifacts = summary.get("artifacts", {})
    missing: list[str] = []
    mismatched: list[str] = []
    for relative, expected in artifacts.items():
        path = root / Path(relative)
        if not path.is_file():
            missing.append(str(relative))
        elif sha(path) != expected:
            mismatched.append(str(relative))
    return {
        "summary_present": True,
        "declared_artifacts": len(artifacts),
        "missing": sorted(missing),
        "mismatched": sorted(mismatched),
    }


def _checkpoint_payload(path: Path) -> dict[str, object]:
    relative_path = path.relative_to(ROOT).as_posix()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:  # pragma: no cover - retained for damaged archives
        return {"path": relative_path, "sha256": sha(path), "load_error": f"{type(error).__name__}: {error}"}
    if isinstance(payload, dict):
        return {
            "path": relative_path,
            "sha256": sha(path),
            "payload_type": "dict",
            "top_level_keys": sorted(str(key) for key in payload),
        }
    return {
        "path": relative_path,
        "sha256": sha(path),
        "payload_type": type(payload).__name__,
        "top_level_keys": [],
    }


def _legacy_component(name: str, config: dict[str, object]) -> dict[str, object]:
    archive_root = Path(config["archive_root"])
    checkpoint_root = Path(config["checkpoint_root"])
    files = _relative_files(archive_root)
    payload_files = sorted(
        path.relative_to(archive_root).as_posix()
        for path in archive_root.rglob("*")
        if path.is_file() and path.name in set(config["expected_payload_files"])
    )
    checkpoints = sorted(checkpoint_root.glob(str(config["checkpoint_glob"]))) if checkpoint_root.is_dir() else []
    declared_payloads = {
        file_name: any(Path(relative).name == file_name for relative in files)
        for file_name in config["expected_payload_files"]
    }
    return {
        "archive_root": archive_root.relative_to(ROOT).as_posix(),
        "archive_present": archive_root.is_dir(),
        "archive_file_count": len(files),
        "archive_files": files,
        "summary_hash_check": _summary_hash_check(archive_root),
        "expected_payload_presence": declared_payloads,
        "payload_files_found": payload_files,
        "checkpoint_root": checkpoint_root.relative_to(ROOT).as_posix(),
        "checkpoint_files": [_checkpoint_payload(path) for path in checkpoints],
        "checkpoint_count": len(checkpoints),
        "legacy_checkpoint_family": ".pt dictionary checkpoint",
        "current_replay_family": "pickle checkpoints plus NPZ predictions",
        "replay_compatible": False,
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new WP2-WP4 archive-component evidence directory")
    current_result_missing = [
        relative for relative in CURRENT_RESULT_FILES
        if not (CURRENT_RESULT_ROOT / relative).is_file()
    ]
    current_dataset_missing = [
        relative for relative in CURRENT_DATASET_FILES
        if not (CURRENT_DATASET_ROOT / relative).is_file()
    ]
    components = {name: _legacy_component(name, config) for name, config in LEGACY_COMPONENTS.items()}
    report = {
        "status": "verified_legacy_components_current_replay_missing",
        "scope": "read-only WP2-WP4 archive and replay-contract inventory",
        "current_replay_contract": {
            "result_root": CURRENT_RESULT_ROOT.relative_to(ROOT).as_posix(),
            "required_files": list(CURRENT_RESULT_FILES),
            "missing_files": current_result_missing,
            "available": not current_result_missing,
            "audit_entrypoint": "SciML/evaluation/audit_learning_existing.py",
        },
        "current_dataset_contract": {
            "dataset_root": CURRENT_DATASET_ROOT.relative_to(ROOT).as_posix(),
            "required_files": list(CURRENT_DATASET_FILES),
            "missing_files": current_dataset_missing,
            "available": not current_dataset_missing,
        },
        "legacy_components": components,
        "interpretation": (
            "Legacy WP2-WP4 summaries and historical .pt model weights are present, "
            "but the current replay result root, current dataset bundle, and saved "
            "prediction/checkpoint contract are incomplete. Legacy weights therefore "
            "remain historical components and cannot be claimed as a current local replay."
        ),
        "fresh_training_calls": 0,
        "fresh_inference_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "source_sha256": sha(Path(__file__)),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", report)
    write_json(output / "manifest.json", {"sha256": {"audit.json": sha(output / "audit.json")}})
    return {
        "status": report["status"],
        "legacy_checkpoint_counts": {
            name: component["checkpoint_count"]
            for name, component in components.items()
        },
        "current_result_missing_count": len(current_result_missing),
        "current_dataset_missing_count": len(current_dataset_missing),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    report = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if report["status"] != "verified_legacy_components_current_replay_missing":
        raise ValueError("Unexpected archive-component audit status")
    if manifest["sha256"]["audit.json"] != sha(output / "audit.json"):
        raise ValueError("Archive-component audit manifest mismatch")
    if report["source_sha256"] != sha(Path(__file__)):
        raise ValueError("Archive-component audit source changed")
    if report["fresh_training_calls"] != 0 or report["fresh_solver_calls"] != 0:
        raise ValueError("Archive-component audit recorded fresh computation")
    current_result = report["current_replay_contract"]
    if current_result["available"] or not current_result["missing_files"]:
        raise ValueError("Current replay contract unexpectedly became complete")
    current_dataset = report["current_dataset_contract"]
    if current_dataset["available"] or not current_dataset["missing_files"]:
        raise ValueError("Current dataset contract unexpectedly became complete")
    for name, component in report["legacy_components"].items():
        if not component["replay_compatible"]:
            continue
        raise ValueError(f"Legacy component {name} was incorrectly marked compatible")
    return {
        "status": "verified_wp2_wp4_archive_components",
        "legacy_checkpoint_counts": {
            name: component["checkpoint_count"]
            for name, component in report["legacy_components"].items()
        },
        "current_result_missing_count": len(current_result["missing_files"]),
        "current_dataset_missing_count": len(current_dataset["missing_files"]),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

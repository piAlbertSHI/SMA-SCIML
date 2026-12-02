"""Check whether archived WP4 cases can be re-exported without a solver run.

The learning archive records the source artifact and run paths for each case.
This read-only audit checks those exact paths, the expected stage checkpoints,
and the retained request provenance. It does not launch MATLAB/Simulink or
modify the archive.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp4_raw_replay_availability_20261202_r1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def run(solver_root: Path, dataset_root: Path, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    solver_root = Path(solver_root).resolve()
    dataset_root = Path(dataset_root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new WP4 raw-replay audit directory")

    case_index = dataset_root / "case_index.csv"
    fields_h5 = dataset_root / "fields.h5"
    artifact_manifest = dataset_root / "artifact_manifest.json"
    provenance_path = dataset_root / "provenance.json"
    for path in (case_index, fields_h5, artifact_manifest, provenance_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    manifest = json.loads(artifact_manifest.read_text(encoding="utf-8"))
    rows = _rows(case_index)
    if not rows:
        raise ValueError("case_index.csv contains no cases")

    manifest_hashes = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    source_hashes = {
        "case_index.csv": sha256(case_index),
        "fields.h5": sha256(fields_h5),
    }
    manifest_hash_matches = {
        name: source_hashes[name] == manifest_hashes[name]
        for name in source_hashes
        if name in manifest_hashes
    }
    if set(manifest_hash_matches) != set(source_hashes) or not all(manifest_hash_matches.values()):
        raise ValueError("dataset source files do not match artifact_manifest.json")

    input_roots = [Path(value).resolve() for value in provenance["input_roots"]]
    root_rows: list[dict[str, object]] = []
    for root in input_roots:
        if not root.is_dir():
            raise FileNotFoundError(f"provenance input root is missing: {root}")
        root_rows.append({"root_name": root.name, "exists": True})

    case_checks: list[dict[str, object]] = []
    for row in rows:
        artifact = Path(row["source_artifact"])
        if not artifact.is_absolute():
            artifact = (solver_root / artifact).resolve()
        case_dir = artifact.parent
        if not any(case_dir.is_relative_to(root) for root in input_roots):
            raise ValueError(f"case source is outside the declared provenance roots: {row['case_id']}")

        request = case_dir / "sciml_case_request.json"
        source_files = {
            "source_artifact": artifact,
            "run_result": case_dir / "run_result.mat",
            "stage2_checkpoint": case_dir / "checkpoints/cycle_001_stage_02_hold_exchange.mat",
            "stage4_checkpoint": case_dir / "checkpoints/cycle_001_stage_04_cooldown_exchange.mat",
        }
        request_present = request.is_file()
        request_hash_matches = (
            request_present
            and bool(row.get("source_request_sha256"))
            and sha256(request) == row["source_request_sha256"]
        )
        case_checks.append(
            {
                "case_id": row["case_id"],
                "request_present": request_present,
                "request_hash_matches": request_hash_matches,
                **{key: path.is_file() for key, path in source_files.items()},
            }
        )

    counts = {
        key: sum(bool(case[key]) for case in case_checks)
        for key in (
            "request_present",
            "request_hash_matches",
            "source_artifact",
            "run_result",
            "stage2_checkpoint",
            "stage4_checkpoint",
        )
    }
    audit = {
        "status": "verified_wp4_raw_replay_sources_unavailable",
        "schema": "wp4_raw_replay_availability_v1",
        "solver_root_name": solver_root.name,
        "dataset_root_name": dataset_root.name,
        "dataset_source_hashes": source_hashes,
        "artifact_manifest_hash_matches": manifest_hash_matches,
        "case_count": len(case_checks),
        "provenance_input_roots": root_rows,
        "case_file_counts": counts,
        "missing_case_ids": {
            key: [case["case_id"] for case in case_checks if not case[key]]
            for key in ("source_artifact", "run_result", "stage2_checkpoint", "stage4_checkpoint")
        },
        "case_checks": case_checks,
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
        "reexport_without_solver_available": False,
        "energy_gate_passed": False,
        "interpretation": (
            "All archived case requests are retained and hash-verifiable, but the per-case compact source artifacts, "
            "raw run_result.mat files, and stage-2/stage-4 exchange checkpoints are absent from their recorded "
            "provenance directories. The existing 63-case HDF5 therefore cannot be re-exported with the missing "
            "semantic fields without recovering the original raw outputs or obtaining a separately authorized new run."
        ),
    }
    output.mkdir(parents=True)
    (output / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return {
        "status": audit["status"],
        "case_count": audit["case_count"],
        "case_file_counts": counts,
        "reexport_without_solver_available": False,
        "fresh_solver_calls": 0,
        "energy_gate_passed": False,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    audit = json.loads((Path(output).resolve() / "audit.json").read_text(encoding="utf-8"))
    counts = audit["case_file_counts"]
    if audit["schema"] != "wp4_raw_replay_availability_v1":
        raise ValueError("unexpected audit schema")
    if audit["case_count"] != 63 or len(audit["case_checks"]) != audit["case_count"]:
        raise ValueError("case coverage does not match the archived 63-case corpus")
    if counts["request_present"] != audit["case_count"] or counts["request_hash_matches"] != audit["case_count"]:
        raise ValueError("retained source requests are incomplete or do not match their recorded hashes")
    if any(counts[key] for key in ("source_artifact", "run_result", "stage2_checkpoint", "stage4_checkpoint")):
        raise ValueError("raw source availability changed; regenerate the audit and review each path")
    if audit["reexport_without_solver_available"] or audit["energy_gate_passed"]:
        raise ValueError("audit unexpectedly enabled re-export or the energy gate")
    return {
        "status": audit["status"],
        "case_count": audit["case_count"],
        "case_file_counts": counts,
        "reexport_without_solver_available": False,
        "fresh_solver_calls": audit["fresh_solver_calls"],
        "energy_gate_passed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = (
        verify(args.output)
        if args.verify_only
        else run(args.solver_root, args.dataset_root, args.output)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

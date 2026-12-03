"""Audit same-case archive copies for exact, no-solver WP4 recovery.

The audit is read-only with respect to simulator and dataset files. It compares
all case-named directories under Output with the hash-bound case requests,
including the merge-quarantine captures, and never opens or runs the solver.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp4_quarantine_candidate_scan_20261203_r3"
REQUIRED_RAW_FILES = {
    "source_artifact": "sciml_case_v11.mat",
    "run_result": "run_result.mat",
    "stage2_checkpoint": "checkpoints/cycle_001_stage_02_hold_exchange.mat",
    "stage4_checkpoint": "checkpoints/cycle_001_stage_04_cooldown_exchange.mat",
}
REDUCED_ARCHIVE_FILES = {
    "run_config": "run_config.mat",
    "cycle_summary": "cycle_summary.mat",
    "energy_table": "no_load_energy_table.mat",
    "state_sync": "state_sync_trace_table.mat",
    "thermal_contract": "thermal_object_contract/thermal_object_contract.mat",
}
FINGERPRINT_FILES = (
    "Run_Simulink_Exchange_Hook.m",
    "Run_GlobalXi_Simulink_Cycles.m",
)
SETTINGS = (
    ("run_options.solver_options.enable_load_refinement", "run_options", "solver_options", "enable_load_refinement"),
    ("run_options.exchange_options.actual_flush_pressure_control_enable_for_target_duty", "run_options", "exchange_options", "actual_flush_pressure_control_enable_for_target_duty"),
    ("run_options.exchange_options.actual_flush_pressure_max_attempts", "run_options", "exchange_options", "actual_flush_pressure_max_attempts"),
    ("run_options.exchange_options.simulink_solver_reltol", "run_options", "exchange_options", "simulink_solver_reltol"),
    ("run_options.exchange_options.simulink_solver_abstol", "run_options", "exchange_options", "simulink_solver_abstol"),
    ("run_options.exchange_options.simulink_solver_max_step", "run_options", "exchange_options", "simulink_solver_max_step"),
)
MATERIAL_LABELS = {"recA": "Parameter 1", "recAS": "Parameter 2", "recAs": "Parameter 2"}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8", newline="\n")


def _stable_case_key(case_id: str) -> str:
    return hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:16]


def _fingerprints(request: dict[str, Any]) -> dict[str, str]:
    records = request.get("implementation_fingerprint", [])
    return {Path(item["path"]).name: str(item["sha256"]) for item in records}


def _nested(request: dict[str, Any], *keys: str) -> Any:
    value: Any = request
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _case_directories(output_root: Path, case_ids: set[str]) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {case_id: [] for case_id in case_ids}
    for current, directories, _ in os.walk(output_root):
        current_path = Path(current)
        for directory in directories:
            if directory in found:
                found[directory].append(current_path / directory)
    for paths in found.values():
        paths.sort(key=lambda item: item.as_posix().casefold())
    return found


def _under_any(path: Path, roots: list[Path]) -> bool:
    resolved = path.resolve()
    for root in roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            pass
    return False


def build_audit(solver_root: Path, dataset_root: Path) -> dict[str, Any]:
    solver_root = solver_root.resolve()
    dataset_root = dataset_root.resolve()
    output_root = solver_root / "Output"
    quarantine_root = output_root / "paper220_merge_quarantine"
    case_index = dataset_root / "case_index.csv"
    provenance_path = dataset_root / "provenance.json"
    manifest_path = dataset_root / "artifact_manifest.json"
    fields_path = dataset_root / "fields.h5"

    for path in (output_root, quarantine_root, case_index, provenance_path, manifest_path, fields_path):
        if not path.exists():
            raise FileNotFoundError(path)

    provenance = _read_json(provenance_path)
    manifest = _read_json(manifest_path)
    manifest_hashes = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    case_index_hash = _sha(case_index)
    fields_hash = _sha(fields_path)
    if manifest_hashes.get("case_index.csv") != case_index_hash:
        raise ValueError("case_index.csv does not match the dataset artifact manifest")
    if manifest_hashes.get("fields.h5") != fields_hash:
        raise ValueError("fields.h5 does not match the dataset artifact manifest")

    with case_index.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 63:
        raise ValueError(f"Expected the archived 63-case dataset, found {len(rows)} rows")
    case_ids = {row["case_id"] for row in rows}
    if len(case_ids) != len(rows):
        raise ValueError("case_index.csv contains duplicate case IDs")

    declared_roots = [Path(value).resolve() for value in provenance["input_roots"]]
    case_dirs = _case_directories(output_root, case_ids)
    root_counts: dict[str, int] = {}
    parameter_counts: dict[str, dict[str, int]] = {}
    counts = {
        "case_id_directories": 0,
        "declared_provenance_directories": 0,
        "non_provenance_directories": 0,
        "quarantine_directories": 0,
        "current_request_hash_matches": 0,
        "exact_request_hash_matches_anywhere": 0,
        "exact_request_hash_matches_outside_declared_provenance": 0,
        "exact_request_hash_matches_in_quarantine": 0,
        "request_output_directories_present": 0,
        "source_artifact_anywhere": 0,
        "run_result_anywhere": 0,
        "stage2_checkpoint_anywhere": 0,
        "stage4_checkpoint_anywhere": 0,
    }
    archive_coverage = {name: 0 for name in REDUCED_ARCHIVE_FILES}
    quarantine_coverage = {name: 0 for name in REDUCED_ARCHIVE_FILES}
    per_case: list[dict[str, Any]] = []
    exemplar: dict[str, Any] | None = None

    for row in rows:
        case_id = row["case_id"]
        material_id = row.get("material_id", "")
        parameter_label = MATERIAL_LABELS.get(material_id)
        if parameter_label is None:
            raise ValueError(f"Unmapped material label in source archive: {material_id}")
        case_key = _stable_case_key(case_id)
        source_artifact = Path(row["source_artifact"])
        if not source_artifact.is_absolute():
            source_artifact = (solver_root / source_artifact).resolve()
        current_case_dir = source_artifact.parent
        current_request_path = current_case_dir / "sciml_case_request.json"
        if not current_request_path.is_file():
            raise FileNotFoundError(f"Hash-bound current request is missing for {case_key}")
        current_request_hash = _sha(current_request_path)
        if current_request_hash != row["source_request_sha256"]:
            raise ValueError(f"Current request hash mismatch for {case_key}")
        current_request = _read_json(current_request_path)
        output_value = _nested(current_request, "run_options", "outputs_dir") or _nested(
            current_request, "exchange_options", "outputs_dir"
        )
        request_output = Path(output_value) if output_value else None
        output_exists = bool(request_output and request_output.is_dir())
        counts["current_request_hash_matches"] += 1
        counts["request_output_directories_present"] += int(output_exists)

        candidates = case_dirs[case_id]
        candidate_records: list[dict[str, Any]] = []
        exact_quarantine_match = False
        case_spec_matches = False
        quarantine_example: dict[str, Any] | None = None
        for candidate in candidates:
            in_declared = _under_any(candidate, declared_roots)
            in_quarantine = _under_any(candidate, [quarantine_root])
            rel = candidate.relative_to(output_root).as_posix()
            top_root = rel.split("/", 1)[0]
            root_counts[top_root] = root_counts.get(top_root, 0) + 1
            counts["case_id_directories"] += 1
            counts["declared_provenance_directories"] += int(in_declared)
            counts["non_provenance_directories"] += int(not in_declared)
            counts["quarantine_directories"] += int(in_quarantine)

            candidate_request_path = candidate / "sciml_case_request.json"
            candidate_request_hash = _sha(candidate_request_path) if candidate_request_path.is_file() else None
            exact_request_match = candidate_request_hash == row["source_request_sha256"]
            if exact_request_match:
                counts["exact_request_hash_matches_anywhere"] += 1
                counts["exact_request_hash_matches_outside_declared_provenance"] += int(
                    not in_declared
                )
            if in_quarantine and exact_request_match:
                exact_quarantine_match = True
            candidate_request = _read_json(candidate_request_path) if candidate_request_path.is_file() else {}
            same_case_spec = bool(candidate_request) and (
                candidate_request.get("case_spec") == current_request.get("case_spec")
            )
            case_spec_matches = case_spec_matches or same_case_spec

            raw_presence = {
                name: (candidate / relative).is_file()
                for name, relative in REQUIRED_RAW_FILES.items()
            }
            for name, present in raw_presence.items():
                counts[f"{name}_anywhere"] += int(present)

            reduced_presence = {
                name: (candidate / relative).is_file()
                for name, relative in REDUCED_ARCHIVE_FILES.items()
            }
            if in_quarantine:
                for name, present in reduced_presence.items():
                    if present:
                        quarantine_coverage[name] = 1
            elif in_declared:
                for name, present in reduced_presence.items():
                    if present:
                        archive_coverage[name] = 1

            if in_quarantine and candidate_request:
                current_fp = _fingerprints(current_request)
                candidate_fp = _fingerprints(candidate_request)
                fingerprints = {
                    name: {
                        "current_sha256": current_fp.get(name),
                        "candidate_sha256": candidate_fp.get(name),
                        "matches": current_fp.get(name) == candidate_fp.get(name),
                    }
                    for name in FINGERPRINT_FILES
                }
                settings = {
                    label: {
                        "current": _nested(current_request, *keys),
                        "candidate": _nested(candidate_request, *keys),
                    }
                    for label, *keys in SETTINGS
                }
                if quarantine_example is None:
                    quarantine_example = {
                        "candidate_request_sha256": candidate_request_hash,
                        "case_spec_matches_current": same_case_spec,
                        "implementation_fingerprints": fingerprints,
                        "solver_settings": settings,
                    }

            candidate_records.append({
                "output_root": top_root,
                "in_declared_provenance": in_declared,
                "in_merge_quarantine": in_quarantine,
                "candidate_request_present": candidate_request_path.is_file(),
                "candidate_request_sha256": candidate_request_hash,
                "request_hash_matches_current": exact_request_match,
                "case_spec_matches_current": same_case_spec,
                "raw_files": raw_presence,
                "reduced_archive_files": reduced_presence,
            })

        quarantine_candidates = [item for item in candidate_records if item["in_merge_quarantine"]]
        parameter_counts.setdefault(parameter_label, {"cases": 0, "quarantine_case_ids": 0})
        parameter_counts[parameter_label]["cases"] += 1
        parameter_counts[parameter_label]["quarantine_case_ids"] += int(bool(quarantine_candidates))
        counts["exact_request_hash_matches_in_quarantine"] += int(exact_quarantine_match)
        exact_anywhere = sum(
            int(candidate["request_hash_matches_current"])
            for candidate in candidate_records
        )
        exact_outside_declared = sum(
            int(candidate["request_hash_matches_current"] and not candidate["in_declared_provenance"])
            for candidate in candidate_records
        )
        per_case.append({
            "case_key": case_key,
            "parameter_label": parameter_label,
            "current_request_hash_verified": True,
            "request_output_directory_present": output_exists,
            "candidate_directory_count": len(candidates),
            "case_spec_match_in_any_candidate": case_spec_matches,
            "exact_request_hash_match_count_anywhere": exact_anywhere,
            "exact_request_hash_match_count_outside_declared_provenance": exact_outside_declared,
            "quarantine_candidate_count": len(quarantine_candidates),
            "quarantine_request_hash_match": exact_quarantine_match,
            "candidates": candidate_records,
        })

        if exemplar is None and quarantine_candidates:
            exemplar = {
                "case_key": case_key,
                "current_request_sha256": current_request_hash,
                "case_spec_matches_current": case_spec_matches,
                **(quarantine_example or {}),
            }

    # Per-case coverage is the measure of interest; cap accumulated directory
    # hits above to booleans so a case with several historical captures counts once.
    for name in REDUCED_ARCHIVE_FILES:
        archive_coverage[name] = sum(
            int(any(candidate["reduced_archive_files"][name] for candidate in item["candidates"]
                    if candidate["in_declared_provenance"]))
            for item in per_case
        )
        quarantine_coverage[name] = sum(
            int(any(candidate["reduced_archive_files"][name] for candidate in item["candidates"]
                    if candidate["in_merge_quarantine"]))
            for item in per_case
        )

    if exemplar is None:
        exemplar = {"status": "no_same_case_quarantine_candidate"}
    return {
        "schema": "wp4_quarantine_candidate_scan_v1",
        "status": "verified_no_exact_no_solver_recovery_from_case_named_archives",
        "solver_root_name": solver_root.name,
        "dataset_root_name": dataset_root.name,
        "quarantine_root_name": quarantine_root.name,
        "input_hashes": {
            "case_index_csv_sha256": case_index_hash,
            "fields_h5_sha256": fields_hash,
            "provenance_json_sha256": _sha(provenance_path),
            "artifact_manifest_sha256": _sha(manifest_path),
            "implementation_sha256": _sha(Path(__file__)),
        },
        "case_count": len(rows),
        "case_directory_counts": counts,
        "case_directory_counts_by_output_root": dict(sorted(root_counts.items())),
        "case_coverage_by_parameter": parameter_counts,
        "reduced_archive_file_case_coverage": {
            "declared_provenance": archive_coverage,
            "merge_quarantine": quarantine_coverage,
        },
        "quarantine_example_comparison": exemplar,
        "per_case": per_case,
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
        "energy_gate_passed": False,
        "reexport_without_solver_available": False,
        "interpretation": (
            "The broader Output search found same-case directories outside the declared provenance roots, including "
            "reduced merge-quarantine records. Their request hashes do not match the 63 hash-bound dataset requests, "
            "and no case-named directory contains the source artifact, run_result.mat, or either exchange checkpoint. "
            "The request-recorded temporary output directories are also absent. The quarantined records are not "
            "substitutable for the archived 63-case source data; no physical re-export is available without recovery "
            "of the original outputs or a separately authorized physical run."
        ),
    }


def verify(output: Path, solver_root: Path, dataset_root: Path) -> dict[str, Any]:
    saved = _read_json(output / "audit.json")
    actual = build_audit(solver_root, dataset_root)
    if actual != saved:
        raise ValueError("Recomputed case-directory and source-hash audit differs from audit.json")
    counts = saved["case_directory_counts"]
    if saved["case_count"] != 63:
        raise ValueError("Unexpected dataset case count")
    if counts["current_request_hash_matches"] != 63:
        raise ValueError("Not all current source requests match their recorded hashes")
    if counts["exact_request_hash_matches_anywhere"] < 63:
        raise ValueError("Not every current request directory was found during the same-case scan")
    if counts["exact_request_hash_matches_outside_declared_provenance"] != 0:
        raise ValueError("An exact request match exists outside the declared provenance roots")
    if counts["exact_request_hash_matches_in_quarantine"] != 0:
        raise ValueError("A quarantine request unexpectedly matches a current dataset request")
    if any(counts[f"{name}_anywhere"] for name in REQUIRED_RAW_FILES):
        raise ValueError("A required raw source appeared; review before using the previous conclusion")
    if counts["request_output_directories_present"] != 0:
        raise ValueError("A request-recorded output directory has reappeared")
    if saved["fresh_solver_calls"] != 0 or saved["fresh_training_calls"] != 0:
        raise ValueError("Unexpected compute recorded by this read-only audit")
    return {
        "status": "verified_wp4_quarantine_candidates_not_replayable",
        "audit_sha256": _sha(output / "audit.json"),
        "case_count": saved["case_count"],
        "case_directory_counts": counts,
        "exact_request_hash_matches_anywhere": counts["exact_request_hash_matches_anywhere"],
        "exact_request_hash_matches_outside_declared_provenance": counts[
            "exact_request_hash_matches_outside_declared_provenance"
        ],
        "exact_request_hash_matches_in_quarantine": counts["exact_request_hash_matches_in_quarantine"],
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
        "energy_gate_passed": False,
    }


def run(solver_root: Path, dataset_root: Path, output: Path) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Preserve prior evidence; choose a new output directory: {output}")
    audit = build_audit(solver_root, dataset_root)
    output.mkdir(parents=True)
    _write_json(output / "audit.json", audit)
    verification = verify(output, solver_root, dataset_root)
    _write_json(output / "verification.json", verification)
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        result = verify(args.output.resolve(), args.solver_root, args.dataset_root)
    else:
        result = run(args.solver_root, args.dataset_root, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

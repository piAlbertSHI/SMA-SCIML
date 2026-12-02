"""Audit whether historical solver archives can share one learning cohort.

The audit is read-only. It verifies archived manifests and request sidecars,
reconciles all overlapping case IDs, separates quality-gated pairs from
historically invalid records, and replays the existing 54-pair HDF5 comparison.
It never invokes MATLAB or any physical solver.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import h5py
import numpy as np

from tools.audit_project_corpora import check_manifest, read_json, read_rows, sha256
from tools.compare_solver_archives import (
    EXCHANGE_FIELDS,
    MECHANICAL_FIELDS,
    trajectory_delta,
)


ROOT = Path(__file__).resolve().parents[1]
SOLVER_ROOT = ROOT.parents[1] / "gx101r1"
OLD_DATASET = SOLVER_ROOT / "SciML/datasets/v1.1-paper220"
CURRENT_DATASET = SOLVER_ROOT / "SciML/datasets/v12-learning-existing63-20260910"
OLD_SOLVER_SNAPSHOT = SOLVER_ROOT / "Transfer/gx101r1_sciml_paper220_remote_20260822_final"
PAIR_AUDIT_ROOT = ROOT / "evidence/local_studies/solver_version_pairs_20261121"
PAIR_SUMMARY = PAIR_AUDIT_ROOT / "summary.json"
PAIR_RECORDS = PAIR_AUDIT_ROOT / "pairs.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/cross_version_compatibility_20261202_r2/audit.json"

REGISTERED_NUMERIC = (
    "radius_m", "thickness_m", "pressure_Pa", "flush_volume_target_ratio",
    "exchange_duration_s", "cold_load_heat_W", "sma_mass_kg",
)
REGISTERED_TEXT = ("case_id", "physical_case_id", "condition_id", "material_id", "cold_load_mode")
CONSTITUTIVE_OPTIONS = (
    "E_A", "E_M", "nu", "H_max", "rho", "c_A", "c_M", "k_A", "k_M",
    "alpha_A", "alpha_M", "ds0", "hc", "Hfor", "M_s", "M_f", "A_s", "A_f",
)
ACCEPTED_CASE_FLAGS = (
    "physics_ok", "paper_grade_valid", "observation_contract_ok", "pump_work_available",
)
PUBLIC_GROUPS = {"recA": "Parameter 1", "recAs": "Parameter 2"}
STAGES = {
    "stage1_loading": {
        "fields": MECHANICAL_FIELDS,
        "axes": ("time_local_s", "radial_coordinate_m"),
    },
    "stage2_hold_exchange": {
        "fields": EXCHANGE_FIELDS,
        "axes": (
            "time_local_s", "sma_strip_coordinate_m",
            "htf_internal_time_local_s", "htf_internal_pipe_index_101",
        ),
    },
    "stage3_unloading": {
        "fields": MECHANICAL_FIELDS,
        "axes": ("time_local_s", "radial_coordinate_m"),
    },
    "stage4_cooldown_exchange": {
        "fields": EXCHANGE_FIELDS,
        "axes": (
            "time_local_s", "sma_strip_coordinate_m",
            "htf_internal_time_local_s", "htf_internal_pipe_index_101",
        ),
    },
}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _true(row: dict[str, str], key: str) -> bool:
    return row.get(key, "").strip().lower() == "true"


def _accepted(case: dict[str, str], cycle: dict[str, str] | None) -> bool:
    return (
        case.get("cycle_count") == "1"
        and all(_true(case, flag) for flag in ACCEPTED_CASE_FLAGS)
        and cycle is not None
        and _true(cycle, "artifact_complete")
    )


def _index_by_id(rows: list[dict[str, str]], name: str) -> dict[str, dict[str, str]]:
    indexed = {row["case_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate case IDs in {name}")
    return indexed


def _first_cycle_index(dataset: Path) -> dict[str, dict[str, str]]:
    rows = [row for row in read_rows(dataset / "cycle_index.csv") if row["cycle_index"] == "1"]
    return _index_by_id(rows, f"{dataset.name}/cycle_index.csv")


def _registered_inputs_equal(old: dict[str, str], new: dict[str, str]) -> bool:
    if any(old.get(key) != new.get(key) for key in REGISTERED_TEXT):
        return False
    return all(float(old[key]) == float(new[key]) for key in REGISTERED_NUMERIC)


def _request_matches_case(request: dict, case: dict[str, str]) -> bool:
    spec = request.get("case_spec", {})
    if any(str(spec.get(key, "")) != case.get(key, "") for key in (
        "case_id", "material_id", "cold_load_mode",
    )):
        return False
    numeric = (
        "radius_m", "thickness_m", "pressure_Pa", "flush_volume_target_ratio",
        "exchange_duration_s", "cold_load_heat_W",
    )
    return all(float(spec[key]) == float(case[key]) for key in numeric) and int(spec["cycle_count"]) == int(case["cycle_count"])


def _request_path(row: dict[str, str]) -> Path:
    return Path(row["source_artifact"]).parent / "sciml_case_request.json"


def _request_fingerprints(request: dict) -> dict[str, str]:
    result = {}
    for record in request.get("implementation_fingerprint", []):
        name = PurePosixPath(record["path"].replace("\\", "/")).name
        if name in result:
            raise ValueError(f"Duplicate implementation fingerprint basename: {name}")
        result[name] = record["sha256"]
    return result


def _fingerprint_relative_path(raw_path: str) -> Path:
    parts = PurePosixPath(raw_path.replace("\\", "/")).parts
    anchors = [index for index, part in enumerate(parts) if part.lower() == "gx101r1"]
    if not anchors or anchors[-1] + 1 >= len(parts):
        raise ValueError(f"Cannot map implementation fingerprint to the solver repository: {raw_path}")
    return Path(*parts[anchors[-1] + 1:])


def _reconcile_fingerprinted_sources(source_records: dict[str, str], root: Path,
                                     label: str, *, require_match: bool) -> dict:
    observed_sources = {}
    for raw_path, expected_hash in sorted(source_records.items()):
        relative = _fingerprint_relative_path(raw_path)
        path = root / relative
        if not path.is_file() and require_match:
            raise FileNotFoundError(f"Missing {label} fingerprinted source: {relative}")
        actual_hash = sha256(path) if path.is_file() else None
        matches = actual_hash == expected_hash
        if require_match and not matches:
            raise ValueError(f"{label} source hash disagrees with request fingerprint: {relative}")
        observed_sources[relative.as_posix()] = {
            "request_sha256": expected_hash,
            "workspace_sha256": actual_hash,
            "matches_request_fingerprint": matches,
        }
    return {
        "all_sources_match": all(
            record["matches_request_fingerprint"] for record in observed_sources.values()
        ),
        "sources": observed_sources,
    }


def _request_differences(old: dict, new: dict, option_changes: dict) -> None:
    for block in ("solver_options", "exchange_options"):
        old_options = old.get("run_options", {}).get(block, {})
        new_options = new.get("run_options", {}).get(block, {})
        for key in sorted(set(old_options) | set(new_options)):
            left, right = old_options.get(key), new_options.get(key)
            if left != right and not any(term in key.lower() for term in ("path", "dir", "root", "file")):
                option_changes[f"{block}.{key}"][_canonical([left, right])] += 1


def _fingerprint_differences(old: dict, new: dict, differences: dict, stable: dict) -> None:
    old_fp, new_fp = _request_fingerprints(old), _request_fingerprints(new)
    for name in sorted(set(old_fp) | set(new_fp)):
        left, right = old_fp.get(name), new_fp.get(name)
        if left != right:
            differences[name][_canonical([left, right])] += 1
        elif left is not None:
            stable[name][_canonical([left, right])] += 1


def _summarize_deltas(records: list[tuple[str, dict]]) -> dict:
    if not records:
        return {"count": 0, "exact_count": 0, "mean_future_rms": None,
                "median_future_rms": None, "max_future_rms": None, "max_case_id": None}
    values = np.asarray([record["future_rms"] for _, record in records], dtype=np.float64)
    max_index = int(np.argmax(values))
    return {
        "count": len(records),
        "exact_count": sum(bool(record["elementwise_equal"]) for _, record in records),
        "mean_future_rms": float(values.mean()),
        "median_future_rms": float(np.median(values)),
        "max_future_rms": float(values[max_index]),
        "max_case_id": records[max_index][0],
    }


def _summarize_paired_values(records: list[tuple[str, list]]) -> dict:
    comparable = []
    for case_id, old_new in records:
        if len(old_new) != 2 or old_new[0] is None or old_new[1] is None:
            continue
        old_value, new_value = float(old_new[0]), float(old_new[1])
        if np.isfinite(old_value) and np.isfinite(new_value):
            comparable.append((case_id, old_value, new_value))
    if not comparable:
        return {"count": 0, "mean_historical": None, "mean_current": None,
                "mean_current_minus_historical": None, "median_absolute_difference": None,
                "p95_absolute_difference": None, "difference_rmse": None}
    old = np.asarray([row[1] for row in comparable], dtype=np.float64)
    current = np.asarray([row[2] for row in comparable], dtype=np.float64)
    delta = current - old
    return {
        "count": len(comparable),
        "mean_historical": float(old.mean()),
        "mean_current": float(current.mean()),
        "mean_current_minus_historical": float(delta.mean()),
        "median_absolute_difference": float(np.median(np.abs(delta))),
        "p95_absolute_difference": float(np.quantile(np.abs(delta), 0.95)),
        "difference_rmse": float(np.sqrt(np.mean(delta ** 2))),
    }


def _verify_paired_summary(actual: dict, expected: dict, label: str) -> None:
    if actual["count"] != expected.get("comparable_pairs", 0):
        raise ValueError(f"Paired scalar count does not replay for {label}")
    if actual["count"] == 0:
        return
    checks = (
        (actual["mean_historical"], expected["old"]["mean"]),
        (actual["mean_current"], expected["new"]["mean"]),
        (actual["mean_current_minus_historical"], expected["new_minus_old"]["mean"]),
        (actual["median_absolute_difference"], expected["new_minus_old"]["median_absolute"]),
        (actual["p95_absolute_difference"], expected["new_minus_old"]["p95_absolute"]),
        (actual["difference_rmse"], expected["new_minus_old"]["rmse"]),
    )
    if any(not np.isclose(left, right, rtol=1e-12, atol=1e-12) for left, right in checks):
        raise ValueError(f"Paired scalar statistics do not replay for {label}")


def _format_changes(changes: dict) -> dict:
    formatted = {}
    for key, values in sorted(changes.items()):
        formatted[key] = [
            {"old": json.loads(pair)[0], "new": json.loads(pair)[1], "case_count": count}
            for pair, count in sorted(values.items())
        ]
    return formatted


def audit(output: Path = DEFAULT_OUTPUT) -> dict:
    old_manifest, _ = check_manifest(OLD_DATASET)
    current_manifest, _ = check_manifest(CURRENT_DATASET)
    old_cases = _index_by_id(read_rows(OLD_DATASET / "case_index.csv"), "old case_index.csv")
    current_cases = _index_by_id(read_rows(CURRENT_DATASET / "case_index.csv"), "current case_index.csv")
    old_cycles = _first_cycle_index(OLD_DATASET)
    current_cycles = _first_cycle_index(CURRENT_DATASET)
    overlap = sorted(set(old_cases) & set(current_cases))
    if not overlap:
        raise ValueError("The two datasets have no overlapping case IDs")

    pair_summary = read_json(PAIR_SUMMARY)
    pair_records = read_json(PAIR_RECORDS)
    if sha256(PAIR_RECORDS) != pair_summary["pairs_sha256"]:
        raise ValueError("Existing paired-version detail file failed its recorded SHA-256")
    pair_by_case = _index_by_id(pair_records, "existing paired-version detail")

    both_accepted: list[str] = []
    old_only_invalid: list[str] = []
    other_status_conflicts: list[str] = []
    parameter_counts = Counter()
    input_mismatches = []
    request_spec_mismatches = []
    constitutive_mismatches = []
    option_changes: dict[str, Counter] = defaultdict(Counter)
    fingerprint_changes: dict[str, Counter] = defaultdict(Counter)
    stable_fingerprints: dict[str, Counter] = defaultdict(Counter)
    historical_source_records: dict[str, str] = {}
    current_source_records: dict[str, str] = {}
    request_hash_checks = Counter()
    raw_artifact_checks = Counter()
    config_hash_equal = 0
    config_hash_bound = 0
    solver_commit_equal = 0
    case_spec_equal = 0
    constitutive_equal = 0
    physics_fingerprints = {"old": Counter(), "current": Counter()}
    pipeline_fingerprints = {"old": Counter(), "current": Counter()}
    field_records_by_parameter: dict[str, dict[str, dict[str, list[tuple[str, dict]]]]] = {
        parameter: {stage: {name: [] for name in spec["fields"]}
                    for stage, spec in STAGES.items()}
        for parameter in ("Parameter 1", "Parameter 2")
    }
    excluded_diagnostics = {}

    for case_id in overlap:
        old_case, current_case = old_cases[case_id], current_cases[case_id]
        old_cycle, current_cycle = old_cycles.get(case_id), current_cycles.get(case_id)
        parameter = PUBLIC_GROUPS.get(old_case.get("material_id", ""))
        if parameter is None or parameter != PUBLIC_GROUPS.get(current_case.get("material_id", "")):
            raise ValueError(f"Unknown or inconsistent Parameter group for {case_id}")
        parameter_counts[parameter] += 1
        if not _registered_inputs_equal(old_case, current_case):
            input_mismatches.append(case_id)

        old_request_path, current_request_path = _request_path(old_case), _request_path(current_case)
        if not old_request_path.is_file() or not current_request_path.is_file():
            raise FileNotFoundError(f"Missing request sidecar for overlapping case {case_id}")
        old_hash, current_hash = sha256(old_request_path), sha256(current_request_path)
        if old_hash != old_case.get("source_request_sha256"):
            raise ValueError(f"Old request hash mismatch for {case_id}")
        if current_hash != current_case.get("source_request_sha256"):
            raise ValueError(f"Current request hash mismatch for {case_id}")
        request_hash_checks["verified_records"] += 2
        request_hash_checks["different_request_hash_pairs"] += old_hash != current_hash
        raw_artifact_checks["old_present"] += Path(old_case["source_artifact"]).is_file()
        raw_artifact_checks["current_present"] += Path(current_case["source_artifact"]).is_file()

        old_request, current_request = read_json(old_request_path), read_json(current_request_path)
        for target, request in ((historical_source_records, old_request),
                                (current_source_records, current_request)):
            for record in request.get("implementation_fingerprint", []):
                raw_path, digest = record["path"], record["sha256"]
                previous = target.setdefault(raw_path, digest)
                if previous != digest:
                    raise ValueError(f"One dataset records inconsistent source fingerprints: {raw_path}")
        case_spec_same = old_request.get("case_spec") == current_request.get("case_spec")
        case_spec_equal += case_spec_same
        if (not case_spec_same or not _request_matches_case(old_request, old_case)
                or not _request_matches_case(current_request, current_case)):
            request_spec_mismatches.append(case_id)
        config_hash_equal += old_case.get("request_config_sha256") == current_case.get("request_config_sha256")
        config_hash_bound += (
            old_case.get("request_config_sha256") == old_case.get("current_config_sha256")
            and current_case.get("request_config_sha256") == current_case.get("current_config_sha256")
        )
        solver_commit_equal += old_case.get("solver_compatibility_commit") == current_case.get("solver_compatibility_commit")

        old_options = old_request.get("run_options", {}).get("solver_options", {})
        current_options = current_request.get("run_options", {}).get("solver_options", {})
        material_same = all(old_options.get(key) == current_options.get(key) for key in CONSTITUTIVE_OPTIONS)
        constitutive_equal += material_same
        if not material_same:
            constitutive_mismatches.append(case_id)
        _request_differences(old_request, current_request, option_changes)
        _fingerprint_differences(old_request, current_request, fingerprint_changes, stable_fingerprints)

        physics_fingerprints["old"][old_case["physics_implementation_fingerprint_sha256"]] += 1
        physics_fingerprints["current"][current_case["physics_implementation_fingerprint_sha256"]] += 1
        pipeline_fingerprints["old"][old_case["pipeline_implementation_fingerprint_sha256"]] += 1
        pipeline_fingerprints["current"][current_case["pipeline_implementation_fingerprint_sha256"]] += 1

        old_ok, current_ok = _accepted(old_case, old_cycle), _accepted(current_case, current_cycle)
        if old_ok and current_ok:
            both_accepted.append(case_id)
        elif not old_ok and current_ok:
            old_only_invalid.append(case_id)
        elif old_ok != current_ok:
            other_status_conflicts.append(case_id)

    if input_mismatches or request_spec_mismatches or constitutive_mismatches:
        raise ValueError(
            "Overlapping registered inputs, request specifications, or constitutive parameters changed: "
            f"inputs={input_mismatches}, request_specs={request_spec_mismatches}, "
            f"constitutive={constitutive_mismatches}"
        )
    if any(count != len(overlap) for count in (
        request_hash_checks["verified_records"] // 2,
        case_spec_equal, config_hash_equal, config_hash_bound,
        solver_commit_equal, constitutive_equal,
    )):
        raise ValueError("An overlap-wide request/config/solver/constitutive binding check failed")
    historical_source_reconciliation = _reconcile_fingerprinted_sources(
        historical_source_records, OLD_SOLVER_SNAPSHOT, "historical snapshot", require_match=True,
    )
    current_source_reconciliation = _reconcile_fingerprinted_sources(
        current_source_records, SOLVER_ROOT, "current workspace", require_match=False,
    )
    if len(both_accepted) != pair_summary["pair_count"] or set(both_accepted) != set(pair_by_case):
        raise ValueError("Strictly accepted overlap does not match the existing paired-version audit")
    if len(old_only_invalid) + len(both_accepted) != len(overlap) or other_status_conflicts:
        raise ValueError("Unexpected quality-gate classification in overlapping case IDs")

    for key in ("physics_ok", "paper_grade_valid", "observation_contract_ok", "pump_work_available"):
        if any(not _true(old_cases[case_id], key) or not _true(current_cases[case_id], key)
               for case_id in both_accepted):
            raise ValueError(f"A paired accepted case lacks required case flag {key}")

    valid_deltas = {stage: {name: [] for name in spec["fields"]} for stage, spec in STAGES.items()}
    invalid_details = {case_id: {"old_accepted": False, "current_accepted": True,
                                 "stage_fields": {}}
                       for case_id in old_only_invalid}

    with h5py.File(OLD_DATASET / "fields.h5", "r") as old_h5, \
            h5py.File(CURRENT_DATASET / "fields.h5", "r") as current_h5:
        for case_id in overlap:
            old_cycle, current_cycle = old_cycles.get(case_id), current_cycles.get(case_id)
            if old_cycle is None or current_cycle is None:
                raise ValueError(f"Missing first-cycle field record for {case_id}")
            old_accepted = case_id in both_accepted
            for stage, spec in STAGES.items():
                old_group = old_h5[old_cycle["hdf5_cycle_group"] + "/" + stage]
                current_group = current_h5[current_cycle["hdf5_cycle_group"] + "/" + stage]
                for axis in spec["axes"]:
                    left = np.asarray(old_group[axis][()])
                    right = np.asarray(current_group[axis][()])
                    np.testing.assert_array_equal(left, right, err_msg=f"Unaligned {axis} for {case_id}")
                for name, (dataset_key, scale) in spec["fields"].items():
                    left = np.asarray(old_group[dataset_key][()], dtype=np.float64) * scale
                    right = np.asarray(current_group[dataset_key][()], dtype=np.float64) * scale
                    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
                        raise ValueError(f"Invalid or unaligned field {stage}/{name} for {case_id}")
                    record = trajectory_delta(left, right)
                    if old_accepted:
                        saved = pair_by_case[case_id]["stages"][stage]["histories"][name]
                        for metric in ("initial_rms", "future_rms", "future_signed_mean",
                                       "increment_rms", "endpoint_rms", "max_abs"):
                            if not np.isclose(record[metric], saved[metric], rtol=1e-12, atol=1e-12):
                                raise ValueError(f"Replay mismatch for {case_id}/{stage}/{name}/{metric}")
                        if record["elementwise_equal"] != saved["elementwise_equal"]:
                            raise ValueError(f"Replay exactness flag mismatch for {case_id}/{stage}/{name}")
                        valid_deltas[stage][name].append((case_id, record))
                        parameter = PUBLIC_GROUPS[old_cases[case_id]["material_id"]]
                        field_records_by_parameter[parameter][stage][name].append((case_id, record))
                    else:
                        invalid_details[case_id]["stage_fields"].setdefault(stage, {})[name] = {
                            "future_rms": record["future_rms"], "max_abs": record["max_abs"],
                        }

    field_summary = {
        stage: {name: _summarize_deltas(records) for name, records in fields.items()}
        for stage, fields in valid_deltas.items()
    }
    field_summary_by_parameter = {
        parameter: {
            stage: {name: _summarize_deltas(records) for name, records in fields.items()}
            for stage, fields in stages.items()
        }
        for parameter, stages in field_records_by_parameter.items()
    }

    paired_metric_records: dict[str, dict[str, list[tuple[str, list]]]] = {
        "performance": defaultdict(list), "exchange_energy": defaultdict(list),
    }
    for case_id in both_accepted:
        parameter = PUBLIC_GROUPS[old_cases[case_id]["material_id"]]
        pair = pair_by_case[case_id]
        for metric, values in pair["performance_old_new"].items():
            paired_metric_records["performance"][metric].append((case_id, values))
        for stage in ("stage2_hold_exchange", "stage4_cooldown_exchange"):
            for metric, values in pair["stages"][stage]["energy_old_new"].items():
                paired_metric_records["exchange_energy"][f"{stage}/{metric}"].append((case_id, values))

    paired_metrics = {
        family: {
            metric: {
                "pooled": _summarize_paired_values(rows),
                "by_public_parameter": {
                    parameter: _summarize_paired_values([
                        row for row in rows
                        if PUBLIC_GROUPS[old_cases[row[0]]["material_id"]] == parameter
                    ])
                    for parameter in ("Parameter 1", "Parameter 2")
                },
            }
            for metric, rows in sorted(metrics.items())
        }
        for family, metrics in paired_metric_records.items()
    }
    for metric, rows in paired_metric_records["performance"].items():
        _verify_paired_summary(
            paired_metrics["performance"][metric]["pooled"],
            pair_summary["performance"][metric], f"pooled performance/{metric}",
        )
        for parameter, material_id in (("Parameter 1", "recA"), ("Parameter 2", "recAs")):
            _verify_paired_summary(
                paired_metrics["performance"][metric]["by_public_parameter"][parameter],
                pair_summary["material_performance"][material_id][metric],
                f"{parameter} performance/{metric}",
            )
    for metric, rows in paired_metric_records["exchange_energy"].items():
        stage, field_name = metric.split("/", maxsplit=1)
        _verify_paired_summary(
            paired_metrics["exchange_energy"][metric]["pooled"],
            pair_summary["exchange_energy"][stage][field_name],
            f"pooled exchange_energy/{metric}",
        )

    report = {
        "status": "completed_read_only_dataset_version_compatibility_audit",
        "audit_source_sha256": {
            "examples/audit_dataset_version_compatibility.py": sha256(Path(__file__)),
            "tools/compare_solver_archives.py": sha256(ROOT / "tools/compare_solver_archives.py"),
            "tools/audit_project_corpora.py": sha256(ROOT / "tools/audit_project_corpora.py"),
        },
        "dataset_versions": {
            "historical": {
                "directory": OLD_DATASET.name,
                "case_rows": len(old_cases),
                "manifest_sha256": sha256(OLD_DATASET / "artifact_manifest.json"),
                "source_content_sha256": old_manifest["source_content_sha256"],
            },
            "current": {
                "directory": CURRENT_DATASET.name,
                "case_rows": len(current_cases),
                "manifest_sha256": sha256(CURRENT_DATASET / "artifact_manifest.json"),
                "source_content_sha256": current_manifest["source_content_sha256"],
            },
        },
        "overlap": {
            "case_id_count": len(overlap),
            "by_public_parameter": dict(sorted(parameter_counts.items())),
            "registered_input_mismatches": len(input_mismatches),
            "request_case_spec_matches": case_spec_equal,
            "request_hashes_verified": request_hash_checks["verified_records"],
            "different_request_hash_pairs": request_hash_checks["different_request_hash_pairs"],
            "same_request_config_hash_pairs": config_hash_equal,
            "request_hashes_match_each_dataset_config": config_hash_bound,
            "same_solver_compatibility_commit_pairs": solver_commit_equal,
            "same_constitutive_parameter_pairs": constitutive_equal,
            "raw_mat_artifacts_present": {
                "historical": raw_artifact_checks["old_present"],
                "current": raw_artifact_checks["current_present"],
                "overlap_count": len(overlap),
            },
        },
        "quality_partition": {
            "accepted_in_both": len(both_accepted),
            "accepted_in_both_by_public_parameter": dict(sorted(Counter(
                PUBLIC_GROUPS[old_cases[case_id]["material_id"]] for case_id in both_accepted
            ).items())),
            "historical_invalid_current_accepted": len(old_only_invalid),
            "other_gate_conflicts": len(other_status_conflicts),
            "historical_invalid_current_accepted_cases": [
                {"case_id": case_id, "public_parameter": PUBLIC_GROUPS[old_cases[case_id]["material_id"]],
                 "historical_flags": {flag: old_cases[case_id].get(flag) for flag in ACCEPTED_CASE_FLAGS},
                 "current_flags": {flag: current_cases[case_id].get(flag) for flag in ACCEPTED_CASE_FLAGS},
                 **invalid_details[case_id]}
                for case_id in old_only_invalid
            ],
        },
        "implementation_identity": {
            "physics_fingerprints": {side: dict(counts) for side, counts in physics_fingerprints.items()},
            "pipeline_fingerprints": {side: dict(counts) for side, counts in pipeline_fingerprints.items()},
            "changed_implementation_sources": _format_changes(fingerprint_changes),
            "unchanged_implementation_sources": _format_changes(stable_fingerprints),
            "changed_run_options": _format_changes(option_changes),
            "source_hash_reconciliation": {
                "historical_snapshot": {
                    "policy": "strict hash match against the preserved historical source snapshot",
                    **historical_source_reconciliation,
                },
                "current_workspace": {
                    "policy": (
                        "report matches and mismatches only; the live workspace may have changed after the archived runs"
                    ),
                    **current_source_reconciliation,
                },
                "interpretation": (
                    "Hash-verified request sidecars bind source fingerprints to each archived run. The live current "
                    "workspace is not assumed to be an immutable copy of the source used for those runs."
                ),
            },
            "core_material_parameters_changed": False,
            "causal_attribution_limit": (
                "Several solver and exchange settings changed together. The paired archive establishes association, "
                "not the separate causal contribution of each setting."
            ),
        },
        "accepted_pair_field_differences": field_summary,
        "accepted_pair_field_differences_by_public_parameter": field_summary_by_parameter,
        "accepted_pair_performance_and_energy_differences": paired_metrics,
        "replay_validation": {
            "existing_pair_count": pair_summary["pair_count"],
            "existing_pairs_sha256": sha256(PAIR_RECORDS),
            "existing_summary_sha256": sha256(PAIR_SUMMARY),
            "field_comparisons_replayed": sum(len(records) for fields in valid_deltas.values()
                                               for records in fields.values()),
            "field_metrics_match_saved_pair_records": True,
            "paired_performance_and_energy_summary_matches_saved_aggregate": True,
            "coordinate_axes_match_for_all_overlaps": True,
            "fresh_physical_solver_calls": 0,
        },
        "compatibility_decision": (
            "Do not pool overlapping cases from these two solver archives into one training/evaluation split. "
            "Keep the current 63-case archive as the primary cohort and retain the 54 valid historical pairs as "
            "a separate solver-version sensitivity cohort. Keep the three historically invalid cases excluded "
            "from accepted-pair aggregates."
        ),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = audit(args.output)
    print(json.dumps({
        "status": report["status"],
        "overlap": report["overlap"]["case_id_count"],
        "accepted_in_both": report["quality_partition"]["accepted_in_both"],
        "historical_invalid_current_accepted": report["quality_partition"]["historical_invalid_current_accepted"],
        "field_replays": report["replay_validation"]["field_comparisons_replayed"],
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

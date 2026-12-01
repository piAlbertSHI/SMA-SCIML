"""Audit the archived multicycle cohort for an HRO training expansion.

This performs data-integrity and state/field-contract checks only. It never
starts the physical solver or fits a model. Parameter 1 and Parameter 2 are
the public labels; archive IDs remain in the evidence bundle for provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from SciML.evaluation.inspect_learning_state_contract import request_initial_state
from SciML.models.v11.state_space import STAGE_NAMES
from SciML.models.v12.learning_boundary_state import update_mechanical, update_side
from SciML.models.v12.learning_historical_rollout import BLOCKS, mask, metadata, odd
from SciML.models.v12.multistep_historical import sha


ROOT = Path(__file__).resolve().parents[1]
SOLVER_REPO = ROOT.parents[1] / "gx101r1"
DATASET_ROOT = SOLVER_REPO / "SciML/datasets/v1.1-paper220"
CURRENT_DATASET_ROOT = SOLVER_REPO / "SciML/datasets/v1.2-confirm-temporal12"
CURRENT_STATE = ROOT / "data/historical12_state.npz"
CURRENT_STATE_META = ROOT / "data/historical12_state.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1"

PUBLIC_GROUPS = {"recA": "Parameter 1", "recAs": "Parameter 2"}
EXPECTED_FIELD_SHAPE = (50, 101)
EXPECTED_MECHANICAL_SHAPE = (50, 51)
STRICT_CASE_FLAGS = ("run_ok", "physics_ok", "observation_contract_ok", "paper_grade_valid")
FIELD_STAGES = ("stage2_hold_exchange", "stage4_cooldown_exchange")
FIELD_STAGE_NUMBERS = (2, 4)
FIELD_CHANNELS = ("sma_strip_T_K_t", "htf_internal_T_K_t")
PHYSICAL_CONTROL_NAMES = (
    "radius_m", "thickness_m", "pressure_Pa", "flush_volume_target_ratio",
    "exchange_duration_s", "Parameter 1 indicator", "Parameter 2 indicator",
    "T_load", "T_unload",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_archive_manifest(root: Path) -> tuple[dict, dict[str, str]]:
    manifest_path = root / "artifact_manifest.json"
    manifest = read_json(manifest_path)
    checked = {}
    seen = set()
    for item in manifest["artifacts"]:
        rel = item["path"]
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()) or rel in seen:
            raise ValueError(f"Invalid archive manifest path: {rel}")
        seen.add(rel)
        if path.stat().st_size != item["bytes"] or hash_file(path) != item["sha256"]:
            raise ValueError(f"Archive artifact failed its manifest check: {rel}")
        checked[rel] = item["sha256"]
    required = {"case_index.csv", "cycle_index.csv", "fields.h5", "quality_report.json", "provenance.json"}
    if not required <= set(checked):
        raise ValueError(f"Archive manifest is missing required files: {sorted(required - set(checked))}")
    return manifest, checked


def _parameter_label(material_id: str) -> str:
    try:
        return PUBLIC_GROUPS[material_id]
    except KeyError as exc:
        raise ValueError(f"Unmapped condition group in archived cohort: {material_id}") from exc


def _resolve_source_request(raw_path: str, case_id: str) -> Path:
    """Resolve a legacy absolute archive path against the current workspace."""
    recorded = Path(raw_path)
    adjacent = recorded.parent / "sciml_case_request.json"
    if adjacent.is_file():
        return adjacent
    candidates = [
        DATASET_ROOT.parent.parent.parent / "Output" / "t",
        SOLVER_REPO / "Output" / "t",
        SOLVER_REPO / "Output" / "sciml_v11_shard_quarantine" / "wp1_v11_temporal12",
    ]
    for root in candidates:
        matches = list(root.glob(f"**/{case_id}/sciml_case_request.json"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Missing source request for {case_id}: {raw_path}")


def _normalized_grid(values: np.ndarray, expected_length: int, name: str) -> tuple[np.ndarray, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (expected_length,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name} coordinate shape or values: {values.shape}")
    delta = np.diff(values)
    if np.any(delta <= 0) or values[-1] <= values[0]:
        raise ValueError(f"Non-increasing {name} coordinates")
    normalized = (values - values[0]) / (values[-1] - values[0])
    reference = np.linspace(0.0, 1.0, expected_length)
    return normalized, float(np.max(np.abs(normalized - reference)))


def _audit_inputs() -> tuple[list[dict[str, str]], dict, dict, dict]:
    if not DATASET_ROOT.is_dir() or not CURRENT_DATASET_ROOT.is_dir():
        raise FileNotFoundError("The adjacent historical development or HRO source dataset is unavailable")
    manifest, checked_artifacts = _check_archive_manifest(DATASET_ROOT)
    cases = read_rows(DATASET_ROOT / "case_index.csv")
    cycles = read_rows(DATASET_ROOT / "cycle_index.csv")
    quality = read_json(DATASET_ROOT / "quality_report.json")
    provenance = read_json(DATASET_ROOT / "provenance.json")
    if len(cases) != quality["case_count"] or len(cycles) != quality["cycle_sample_count"]:
        raise ValueError("Archive indexes disagree with the stored quality report")
    if manifest["source_content_sha256"] != quality["source_content_sha256"]:
        raise ValueError("Archive source-content identity disagrees across its records")

    selected = [row for row in cases if int(row["cycle_count"]) in (2, 3)]
    if len(selected) != 12 or Counter(int(row["cycle_count"]) for row in selected) != Counter({2: 10, 3: 2}):
        raise ValueError("Expected the archived 10 two-cycle and 2 three-cycle cases")
    if len({row["case_id"] for row in selected}) != 12 or len({row["condition_id"] for row in selected}) != 12:
        raise ValueError("The selected multicycle cohort contains duplicate identities")
    if any(row["material_id"] not in PUBLIC_GROUPS for row in selected):
        raise ValueError("The selected cohort contains an unmapped Parameter group")
    if Counter(_parameter_label(row["material_id"]) for row in selected) != Counter({"Parameter 1": 6, "Parameter 2": 6}):
        raise ValueError("Expected six archived multicycle cases in each Parameter group")
    if any(row[key].lower() != "true" for row in selected for key in STRICT_CASE_FLAGS):
        raise ValueError("A selected case failed a required source or physics validity flag")
    if any(row.get("htf_internal_full_field_available", "").lower() != "true" for row in selected):
        raise ValueError("A selected case lacks the HTF internal field required by HRO")

    current_meta = read_json(CURRENT_STATE_META)
    if sha(CURRENT_STATE) != current_meta["snapshot_sha256"]:
        raise ValueError("Current HRO state snapshot checksum mismatch")
    with np.load(CURRENT_STATE, allow_pickle=False) as state:
        current_case_ids = set(state["case_ids"].astype(str).tolist())
    current_rows = read_rows(CURRENT_DATASET_ROOT / "case_index.csv")
    current_by_id = {row["case_id"]: row for row in current_rows}
    if not current_case_ids <= set(current_by_id):
        raise ValueError("The HRO state snapshot contains case IDs missing from its source index")
    current_condition_ids = {current_by_id[case_id]["condition_id"] for case_id in current_case_ids}
    overlap = sorted({row["condition_id"] for row in selected} & current_condition_ids)
    if overlap:
        raise ValueError(f"Archived expansion cases overlap current HRO conditions: {overlap}")
    current_physics = {current_by_id[case_id]["physics_implementation_fingerprint_sha256"]
                       for case_id in current_case_ids}
    archived_physics = {row["physics_implementation_fingerprint_sha256"] for row in selected}
    if len(current_physics) != 1 or archived_physics != current_physics:
        raise ValueError("Archived expansion cases do not share the current HRO physics fingerprint")
    if len({row["pipeline_implementation_fingerprint_sha256"] for row in selected}) != 1:
        raise ValueError("The archived multicycle subset mixes pipeline fingerprints")

    return selected, manifest, {"artifact_hashes": checked_artifacts, "provenance": provenance,
                                "quality": quality}, {
                                    "current_condition_ids": current_condition_ids,
                                    "current_physics_fingerprint": next(iter(current_physics)),
                                    "current_case_ids": current_case_ids,
                                }


def analyze() -> tuple[dict, dict[str, np.ndarray]]:
    selected, archive_manifest, archive_metadata, current = _audit_inputs()
    ordered_two = sorted((row for row in selected if int(row["cycle_count"]) == 2),
                         key=lambda row: (_parameter_label(row["material_id"]), row["case_id"]))
    ordered_three = sorted((row for row in selected if int(row["cycle_count"]) == 3),
                           key=lambda row: (_parameter_label(row["material_id"]), row["case_id"]))

    source_checks = []
    stage_field_records: dict[str, list[np.ndarray]] = {row["case_id"]: [] for row in selected}
    stage_time_deviation = []
    mechanical_grid_deviation = []
    sma_grid_deviation = []
    htf_grid_deviation = []
    transition_records: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[int], list[int]]] = {}
    controls: dict[str, np.ndarray] = {}
    initials: dict[str, np.ndarray] = {}

    with h5py.File(DATASET_ROOT / "fields.h5", "r") as archive:
        for row in selected:
            case_id = row["case_id"]
            label = _parameter_label(row["material_id"])
            request_file = _resolve_source_request(row["source_artifact"], case_id)
            if hash_file(request_file) != row["source_request_sha256"]:
                raise ValueError(f"Source request hash mismatch for {case_id}")
            request = read_json(request_file)
            control = np.asarray(metadata(request), dtype=np.float64)
            if control.shape != (9,) or not np.isfinite(control).all():
                raise ValueError(f"Invalid physical condition vector for {case_id}")
            expected = np.array([float(row[name]) for name in PHYSICAL_CONTROL_NAMES[:5]])
            if not np.allclose(control[:5], expected, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Recorded physical input vector disagrees with request metadata for {case_id}")
            if control[5] + control[6] != 1.0:
                raise ValueError(f"Parameter indicator does not identify exactly one group for {case_id}")
            if (label == "Parameter 1") != (control[5] == 1.0):
                raise ValueError(f"Public Parameter label disagrees with the encoded condition for {case_id}")

            cycles_group = archive[row["hdf5_group"] + "/cycles"]
            expected_cycle_keys = {f"cycle_{index:03d}" for index in range(1, int(row["cycle_count"]) + 1)}
            if set(cycles_group.keys()) != expected_cycle_keys:
                raise ValueError(f"Incomplete cycle groups in the field archive for {case_id}")
            first_stage = cycles_group["cycle_001/stage1_loading"]
            declared_initial = np.asarray(request_initial_state(request), dtype=np.float64)
            if declared_initial.shape != (414,):
                raise ValueError(f"Unexpected declared state dimension for {case_id}")
            initial = np.r_[update_mechanical(declared_initial, first_stage, 0), np.zeros(101)]
            if initial.shape != (515,) or not np.isfinite(initial).all():
                raise ValueError(f"Invalid reconstructed initial state for {case_id}")
            initials[case_id] = initial
            controls[case_id] = control

            before_states = []
            after_states = []
            transition_cycles = []
            transition_stages = []
            previous = initial.copy()
            check = {
                "case_id": case_id,
                "parameter_label": label,
                "cycle_count": int(row["cycle_count"]),
                "condition_id": row["condition_id"],
                "source_artifact_sha256": row["source_artifact_sha256"],
                "source_request_sha256": row["source_request_sha256"],
                "first_mechanics_vs_declared_rest_max": float(np.max(np.abs(initial[:204] - declared_initial[:204]))),
                "field_reconstruction_max_K": 0.0,
                "maximum_inactive_state_change": 0.0,
                "restart_state_changes": [],
                "field_shape_checks": [],
            }

            for cycle in range(1, int(row["cycle_count"]) + 1):
                group = cycles_group[f"cycle_{cycle:03d}"]
                s1, s2, s3, s4 = (group[name] for name in STAGE_NAMES)
                if cycle > 1:
                    restart = previous.copy()
                    restart[:414] = update_mechanical(previous[:414], s1, 0)
                    before_states.append(previous.copy())
                    after_states.append(restart.copy())
                    transition_cycles.append(cycle - 1)
                    transition_stages.append(5)
                    check["restart_state_changes"].append({
                        block: float(np.max(np.abs(restart[slc] - previous[slc])))
                        for block, slc in BLOCKS.items() if block in ("sma_K", "xi", "u_m", "w_m")
                    })
                    previous = restart

                b2 = previous.copy()
                b2[:414] = update_mechanical(b2[:414], s1, -1)
                b2[102:153] = np.asarray(s2["sma_T_in_51_K"])
                b2[204:305] = np.asarray(s2["htf_internal_T_K_t"])[0]
                b2[:414] = update_side(b2[:414], s2, 0, 2)
                b2[414:515] = odd(np.asarray(s2["sma_strip_T_K_t"])[0])
                b3 = b2.copy()
                b3[:414] = update_mechanical(b3[:414], s3, 0)
                b3[204:305] = np.asarray(s2["htf_internal_T_K_t"])[-1]
                b3[:414] = update_side(b3[:414], s2, 1, 2)
                b3[414:515] = odd(np.asarray(s2["sma_strip_T_K_t"])[-1])
                b4 = b3.copy()
                b4[:414] = update_mechanical(b4[:414], s3, -1)
                b4[102:153] = np.asarray(s4["sma_T_in_51_K"])
                b4[305:406] = np.asarray(s4["htf_internal_T_K_t"])[0]
                b4[:414] = update_side(b4[:414], s4, 0, 4)
                b4[414:515] = odd(np.asarray(s4["sma_strip_T_K_t"])[0])
                b5 = b4.copy()
                b5[102:153] = np.asarray(s4["sma_T_out_51_K"])
                b5[305:406] = np.asarray(s4["htf_internal_T_K_t"])[-1]
                b5[:414] = update_side(b5[:414], s4, 1, 4)
                b5[414:515] = odd(np.asarray(s4["sma_strip_T_K_t"])[-1])

                for stage_number, before, after in (
                    (1, previous, b2), (2, b2, b3), (3, b3, b4), (4, b4, b5)
                ):
                    if not np.isfinite(after).all():
                        raise ValueError(f"Nonfinite reconstructed state for {case_id}, cycle {cycle}, stage {stage_number}")
                    inactive_change = float(np.max(np.abs(before[~mask(stage_number)] - after[~mask(stage_number)])))
                    check["maximum_inactive_state_change"] = max(check["maximum_inactive_state_change"], inactive_change)
                    if inactive_change != 0.0:
                        raise ValueError(f"Inactive state ownership changed for {case_id}, cycle {cycle}, stage {stage_number}")
                    before_states.append(before.copy())
                    after_states.append(after.copy())
                    transition_cycles.append(cycle)
                    transition_stages.append(stage_number)

                for boundary, stage_group in ((b2, s2), (b4, s4)):
                    radial = boundary[102:153]
                    reconstruction = np.r_[radial[:0:-1], radial] + boundary[414:515]
                    measured = np.asarray(stage_group["sma_strip_T_K_t"])[0]
                    error = float(np.max(np.abs(reconstruction - measured)))
                    check["field_reconstruction_max_K"] = max(check["field_reconstruction_max_K"], error)
                    if error > 1e-9:
                        raise ValueError(f"State does not reconstruct archived SMA entry field for {case_id}")

                for field_stage_name in FIELD_STAGES:
                    stage_group = group[field_stage_name]
                    time, time_deviation = _normalized_grid(np.asarray(stage_group["time_local_s"]), 50,
                                                            f"{case_id} {field_stage_name} time")
                    stage_time_deviation.append(time_deviation)
                    sma_coord, sma_deviation = _normalized_grid(np.asarray(stage_group["sma_strip_coordinate_m"]),
                                                               101, f"{case_id} SMA field")
                    htf_coord, htf_deviation = _normalized_grid(np.asarray(stage_group["htf_internal_pipe_index_101"]),
                                                               101, f"{case_id} HTF field")
                    sma_grid_deviation.append(sma_deviation)
                    htf_grid_deviation.append(htf_deviation)
                    sma = np.asarray(stage_group["sma_strip_T_K_t"], dtype=np.float64)
                    htf = np.asarray(stage_group["htf_internal_T_K_t"], dtype=np.float64)
                    if sma.shape != EXPECTED_FIELD_SHAPE or htf.shape != EXPECTED_FIELD_SHAPE:
                        raise ValueError(f"Unexpected field tensor shape for {case_id} {field_stage_name}")
                    if not np.isfinite(sma).all() or not np.isfinite(htf).all():
                        raise ValueError(f"Nonfinite temperature field for {case_id} {field_stage_name}")
                    stage_field_records[case_id].append(np.stack((sma, htf)))
                    check["field_shape_checks"].append({
                        "cycle": cycle,
                        "stage": FIELD_STAGE_NUMBERS[FIELD_STAGES.index(field_stage_name)],
                        "sma_shape": list(sma.shape),
                        "htf_shape": list(htf.shape),
                        "normalized_time_grid_max_deviation": time_deviation,
                        "normalized_sma_coordinate_max_deviation": sma_deviation,
                        "normalized_htf_coordinate_max_deviation": htf_deviation,
                    })
                for mechanical_name in ("stage1_loading", "stage3_unloading"):
                    coordinate, deviation = _normalized_grid(np.asarray(group[mechanical_name]["radial_coordinate_m"]),
                                                             51, f"{case_id} {mechanical_name} radial")
                    mechanical_grid_deviation.append(deviation)

                previous = b5

            expected_transition_count = 9 if int(row["cycle_count"]) == 2 else 14
            if len(after_states) != expected_transition_count:
                raise ValueError(f"Unexpected transition count for {case_id}: {len(after_states)}")
            transition_records[case_id] = (before_states, after_states, transition_cycles, transition_stages)
            source_checks.append(check)

    def pack(rows: list[dict[str, str]], expected_cycles: int) -> dict[str, np.ndarray]:
        ids = [row["case_id"] for row in rows]
        labels = [_parameter_label(row["material_id"]) for row in rows]
        expected_transition_count = 9 if expected_cycles == 2 else 14
        expected_field_count = 4 if expected_cycles == 2 else 6
        records = [transition_records[case_id] for case_id in ids]
        return {
            f"{expected_cycles}cycle_case_ids": np.asarray(ids, dtype=f"U{max(map(len, ids))}"),
            f"{expected_cycles}cycle_condition_ids": np.asarray([row["condition_id"] for row in rows], dtype="U40"),
            f"{expected_cycles}cycle_parameter_labels": np.asarray(labels, dtype="U16"),
            f"{expected_cycles}cycle_initial": np.stack([initials[case_id] for case_id in ids]),
            f"{expected_cycles}cycle_control": np.stack([controls[case_id] for case_id in ids]),
            f"{expected_cycles}cycle_state_before": np.stack([record[0] for record in records]),
            f"{expected_cycles}cycle_state_after": np.stack([record[1] for record in records]),
            f"{expected_cycles}cycle_transition_cycle": np.asarray([record[2] for record in records], dtype=np.int64),
            f"{expected_cycles}cycle_transition_stage": np.asarray([record[3] for record in records], dtype=np.int64),
            f"{expected_cycles}cycle_field_truth": np.stack([stage_field_records[case_id] for case_id in ids]),
            f"{expected_cycles}cycle_field_cycle_stage": np.asarray(
                [(cycle, stage) for cycle in range(1, expected_cycles + 1) for stage in FIELD_STAGE_NUMBERS],
                dtype=np.int64),
            "parameter_control_names": np.asarray(PHYSICAL_CONTROL_NAMES, dtype="U40"),
        }

    arrays = {**pack(ordered_two, 2), **pack(ordered_three, 3)}
    values = np.stack([controls[row["case_id"]] for row in selected])
    physical_ranges = {
        name: {"minimum": float(values[:, index].min()), "maximum": float(values[:, index].max()),
               "unique_values": int(len(np.unique(values[:, index])))}
        for index, name in enumerate(PHYSICAL_CONTROL_NAMES)
    }
    source_case_hashes = {}
    for row in selected:
        source = Path(row["source_artifact"])
        request = source.parent / "sciml_case_request.json"
        source_case_hashes[row["case_id"]] = {
            "source_artifact_sha256_declared": row["source_artifact_sha256"],
            "source_request_sha256": row["source_request_sha256"],
            "source_artifact_file_available": Path(row["source_artifact"]).is_file(),
            "hdf5_group": row["hdf5_group"],
        }
    code_paths = (
        Path(__file__),
        ROOT / "SciML/models/v12/learning_historical_rollout.py",
        ROOT / "SciML/models/v12/learning_boundary_state.py",
        ROOT / "SciML/evaluation/inspect_learning_state_contract.py",
        ROOT / "SciML/models/v11/state_space.py",
    )
    report = {
        "status": "passed_archived_multicycle_state_field_contract_audit",
        "archive": "v1.1-paper220",
        "archive_manifest_sha256": hash_file(DATASET_ROOT / "artifact_manifest.json"),
        "archive_manifest_artifacts_checked": len(archive_metadata["artifact_hashes"]),
        "current_hro_state_sha256": sha(CURRENT_STATE),
        "current_hro_physics_fingerprint": current["current_physics_fingerprint"],
        "archived_physics_fingerprint": next(iter({row["physics_implementation_fingerprint_sha256"] for row in selected})),
        "archived_pipeline_fingerprint": next(iter({row["pipeline_implementation_fingerprint_sha256"] for row in selected})),
        "case_count": len(selected),
        "cycle_counts": {"two_cycle": len(ordered_two), "three_cycle": len(ordered_three)},
        "counts_by_parameter": {
            label: {"two_cycle_fit_candidates": sum(_parameter_label(row["material_id"]) == label for row in ordered_two),
                    "three_cycle_holdout_candidates": sum(_parameter_label(row["material_id"]) == label for row in ordered_three)}
            for label in ("Parameter 1", "Parameter 2")
        },
        "exact_condition_overlap_with_current_hro": 0,
        "source_validity": {key: "true for all 12 selected cases" for key in STRICT_CASE_FLAGS},
        "source_request_sidecar_hashes_checked": len(source_case_hashes),
        "source_mat_artifact_hashes_checked": 0,
        "source_mat_artifacts_available": sum(row["source_artifact_file_available"] for row in source_case_hashes.values()),
        "source_artifact_hashes_declared_in_index": len(source_case_hashes),
        "source_case_hashes": source_case_hashes,
        "transition_counts": {"two_cycle_per_case": 9, "three_cycle_per_case": 14,
                              "total_reconstructed": sum(len(value[1]) for value in transition_records.values())},
        "field_samples": {"two_cycle": len(ordered_two) * 4, "three_cycle": len(ordered_three) * 6,
                          "tensor_shape_per_channel": list(EXPECTED_FIELD_SHAPE),
                          "channels": ["SMA strip temperature", "HTF internal temperature"]},
        "state_checks": {
            "dimension": 515,
            "maximum_first_mechanics_vs_declared_rest": max(x["first_mechanics_vs_declared_rest_max"] for x in source_checks),
            "maximum_sma_entry_field_reconstruction_error_K": max(x["field_reconstruction_max_K"] for x in source_checks),
            "maximum_inactive_state_change": max(x["maximum_inactive_state_change"] for x in source_checks),
            "restart_transition_count": sum(len(x["restart_state_changes"]) for x in source_checks),
        },
        "grid_checks": {
            "mechanical_shape_per_time": list(EXPECTED_MECHANICAL_SHAPE),
            "thermal_shape_per_field": list(EXPECTED_FIELD_SHAPE),
            "maximum_normalized_mechanical_grid_deviation": max(mechanical_grid_deviation),
            "maximum_normalized_sma_grid_deviation": max(sma_grid_deviation),
            "maximum_normalized_htf_grid_deviation": max(htf_grid_deviation),
            "maximum_normalized_time_grid_deviation": max(stage_time_deviation),
        },
        "physical_input_ranges": physical_ranges,
        "fit_and_holdout_policy": {
            "eligible_fit_cases": "all 10 archived two-cycle cases, five per Parameter group",
            "reserved_temporal_holdout": "both archived three-cycle cases, one per Parameter group",
            "current_hro_validation_cases": "not included in this derived archive pack",
            "sealed_or_previously_opened_test_cases_used_for_selection": False,
        },
        "interpretation": (
            "The archived cohort is structurally eligible for a separate HRO expansion screen: "
            "physics fingerprints match, condition IDs are disjoint, source flags pass, state transitions "
            "reconstruct with exact inactive-channel ownership, and field/time grids match the current "
            "model's 515-state and 50x101 contracts. The export pipeline fingerprint differs, so the "
            "derived pack must retain its provenance. Source request sidecars and the HDF5 manifest were "
            "verified, but the raw MAT artifacts referenced by the case index are not locally available. "
            "This audit does not establish predictive accuracy."
        ),
        "not_established": [
            "parameter interpolation or a new Parameter group",
            "independent material or grid transfer",
            "energy closure or performance prediction",
            "independent experimental or finite-element agreement",
        ],
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
        "source_code_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in code_paths},
    }
    return report, arrays


def _make_protocol() -> dict:
    _, _, archive_metadata, current = _audit_inputs()
    checked = archive_metadata["artifact_hashes"]
    return {
        "status": "written_before_archived_multicycle_expansion_audit",
        "experiment": "hro_archived_multicycle_expansion_20261130_r1",
        "public_parameter_labels": ["Parameter 1", "Parameter 2"],
        "group_definition": "Two categorical condition groups; continuous design variables remain explicit inputs.",
        "data_policy": {
            "existing_archived_data_only": True,
            "fresh_physical_solver_calls": 0,
            "training_or_model_selection": False,
            "github_push": False,
        },
        "source_data": {
            "archive": "../../gx101r1/SciML/datasets/v1.1-paper220",
            "archive_manifest_sha256": hash_file(DATASET_ROOT / "artifact_manifest.json"),
            "current_hro_state": "data/historical12_state.npz",
            "current_hro_state_sha256": sha(CURRENT_STATE),
            "current_physics_fingerprint": current["current_physics_fingerprint"],
            "archived_case_index_sha256": checked["case_index.csv"],
            "archived_cycle_index_sha256": checked["cycle_index.csv"],
            "archived_fields_sha256": checked["fields.h5"],
            "current_source_manifest_sha256": hash_file(CURRENT_DATASET_ROOT / "artifact_manifest.json"),
            "current_condition_count": len(current["current_condition_ids"]),
        },
        "eligibility": {
            "required_case_flags": list(STRICT_CASE_FLAGS),
            "required_physics_fingerprint_match": True,
            "required_zero_condition_id_overlap": True,
            "source_request_sidecars_hash_verified": True,
            "raw_mat_artifact_hash_reverified": False,
            "field_archive_manifest_hash_verified": True,
            "fit_cases": "all valid two-cycle cases in the historical development archive",
            "reserved_holdout": "all valid three-cycle cases in the historical development archive",
        },
        "expected_inventory": {
            "two_cycle_cases": 10,
            "three_cycle_cases": 2,
            "each_parameter_group_cases": 6,
            "public_display_labels": ["Parameter 1", "Parameter 2"],
        },
        "state_contract": {
            "dimension": 515,
            "expected_two_cycle_transitions_per_case": 9,
            "expected_three_cycle_transitions_per_case": 14,
            "exact_inactive_channel_ownership": True,
            "maximum_sma_entry_reconstruction_error_K": 1e-9,
        },
        "field_contract": {
            "channels": ["SMA strip temperature", "HTF internal temperature"],
            "field_shape_per_channel": list(EXPECTED_FIELD_SHAPE),
            "field_stages": list(FIELD_STAGE_NUMBERS),
            "cycle_stage_grid_uniform_tolerance": 1e-10,
        },
        "source_code_sha256": {
            "examples/audit_historical_multicycle_expansion.py": sha(Path(__file__)),
            "SciML/models/v12/learning_historical_rollout.py": sha(ROOT / "SciML/models/v12/learning_historical_rollout.py"),
        },
    }


def _write_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve existing audit evidence; choose a new output directory")
    output.mkdir(parents=True)
    protocol = _make_protocol()
    write_json(output / "protocol.json", protocol)
    report, arrays = analyze()
    if report["grid_checks"]["maximum_normalized_time_grid_deviation"] > 1e-10:
        raise ValueError("Archived time grids are not compatible with the registered normalized-time HRO contract")
    derived_path = output / "derived_multicycle_cases.npz"
    _write_arrays(derived_path, arrays)
    report["derived_data"] = {
        "path": derived_path.name,
        "sha256": sha(derived_path),
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()},
    }
    write_json(output / "audit.json", report)
    write_json(output / "summary.json", {
        "status": report["status"],
        "case_count": report["case_count"],
        "counts_by_parameter": report["counts_by_parameter"],
        "exact_condition_overlap_with_current_hro": report["exact_condition_overlap_with_current_hro"],
        "maximum_sma_entry_field_reconstruction_error_K": report["state_checks"]["maximum_sma_entry_field_reconstruction_error_K"],
        "maximum_normalized_time_grid_deviation": report["grid_checks"]["maximum_normalized_time_grid_deviation"],
        "derived_data_sha256": report["derived_data"]["sha256"],
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
    })
    return read_json(output / "summary.json")


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = read_json(output / "protocol.json")
    report = read_json(output / "audit.json")
    summary = read_json(output / "summary.json")
    if protocol["experiment"] != "hro_archived_multicycle_expansion_20261130_r1":
        raise ValueError("Unexpected archived multicycle protocol")
    if sha(DATASET_ROOT / "artifact_manifest.json") != protocol["source_data"]["archive_manifest_sha256"]:
        raise ValueError("Historical archive manifest changed after the audit")
    if sha(CURRENT_STATE) != protocol["source_data"]["current_hro_state_sha256"]:
        raise ValueError("Current HRO state snapshot changed after the audit")
    regenerated, arrays = analyze()
    if regenerated != {key: value for key, value in report.items() if key != "derived_data"}:
        raise ValueError("Read-only archived cohort audit did not reproduce its saved report")
    derived_path = output / report["derived_data"]["path"]
    if sha(derived_path) != report["derived_data"]["sha256"]:
        raise ValueError("Derived archived cohort data hash mismatch")
    with np.load(derived_path, allow_pickle=False) as saved:
        if set(saved.files) != set(arrays):
            raise ValueError("Derived cohort array keys changed")
        for key, expected in arrays.items():
            if not np.array_equal(saved[key], expected):
                raise ValueError(f"Derived cohort array does not replay exactly: {key}")
    if summary["status"] != report["status"] or summary["fresh_solver_calls"] != 0 or summary["fresh_training_calls"] != 0:
        raise ValueError("Saved audit summary is inconsistent")
    return {"status": "verified_archived_multicycle_expansion_audit", "case_count": report["case_count"],
            "derived_data_sha256": report["derived_data"]["sha256"], "fresh_solver_calls": 0,
            "fresh_training_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Run the read-only audit without writing artifacts")
    args = parser.parse_args()
    if args.verify_only and args.check_only:
        parser.error("Choose only one of --verify-only or --check-only")
    if args.check_only:
        report, _ = analyze()
        print(json.dumps({key: report[key] for key in (
            "status", "case_count", "counts_by_parameter", "exact_condition_overlap_with_current_hro",
            "state_checks", "grid_checks", "fresh_solver_calls", "fresh_training_calls",
        )}, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        result = verify(args.output) if args.verify_only else run(args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

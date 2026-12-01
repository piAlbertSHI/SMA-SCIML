"""Audit cycle-indexed Parameter 1/2 HTF readout composition on validation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import hro_parameter_time_gate_head_bank as screen
from .hro_internal_validation import VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator
from SciML.models.v13.parameter_routed_hro import ParameterRoutedHRO


OUTPUT = screen.DEFAULT_OUTPUT / "cycle_routed_audit.json"
FEATURES = {"Parameter 1": [1.0, 0.0], "Parameter 2": [0.0, 1.0]}
TIME_MASKS = {
    "entry": lambda t: t == 0.0,
    "early_outer": lambda t: (t >= 1.0 / 49.0) & (t <= 0.20),
    "mid": lambda t: (t > 0.20) & (t <= 0.60),
    "late": lambda t: t >= 0.60,
    "all": lambda t: np.ones_like(t, dtype=bool),
}
RADIAL_MASKS = {
    "all": lambda r: np.ones_like(r, dtype=bool),
    "outer": lambda r: r >= 0.80,
}


def _metrics(prediction: dict, truth: np.ndarray, sample: int, field_index: int) -> dict:
    values = {}
    times = np.linspace(0.0, 1.0, truth.shape[3])
    positions = np.linspace(0.0, 1.0, truth.shape[4])
    for time_name, time_selector in TIME_MASKS.items():
        for radial_name, radial_selector in RADIAL_MASKS.items():
            mask = time_selector(times)[:, None] & radial_selector(positions)[None, :]
            error = prediction["fields"][sample, field_index, 1][mask] - truth[sample, field_index, 1][mask]
            values[f"{time_name}_{radial_name}_rmse_K"] = float(np.sqrt(np.mean(np.square(error))))
    return values


def _relative(reference: dict, candidate: dict) -> dict:
    return {key: (candidate[key] / value - 1.0 if value else 0.0)
            for key, value in reference.items()}


def _max_abs(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def _write_json_replace(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run() -> dict:
    arrays, all_ids, data_hashes = training_data()
    if data_hashes is None:
        raise ValueError("Training data snapshot has no checksum")
    ids = list(VALIDATION_CASE_IDS)
    labels = [screen._parameter_label(case_id) for case_id in ids]
    validation_arrays = _case_subset(arrays, all_ids, ids)
    truth = validation_arrays["fields"].numpy()
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    per_seed = {}
    gates_by_seed: dict[str, dict] = {label: {} for label in screen.GROUPS}
    max_invariance = {
        "states": 0.0, "sma_fields": 0.0, "stage2_htf": 0.0,
        "field_entry_htf": 0.0, "cycle1_stage4_htf": 0.0,
    }
    for seed in screen.SEEDS:
        reference_model = HierarchicalStateOperator.load(screen._sma_path(seed))
        adapter_paths = {
            label: screen.DEFAULT_OUTPUT / branch / f"s{seed}/model.pt"
            for branch, label in (("parameter_1_time_gated", "Parameter 1"),
                                  ("parameter_2_time_gated", "Parameter 2"))
        }
        routed = ParameterRoutedHRO(
            screen._sma_path(seed), adapter_paths, FEATURES,
            first_routed_cycle=2, target_stage=4,
            invariance_tolerance=screen.INVARIANCE_TOLERANCE,
        )
        material_features = screen._material_features(ids)
        with torch.no_grad():
            reference_output = reference_model(
                validation_arrays["initial"], validation_arrays["control"], 2,
                times=times, positions=positions, material_features=material_features,
            )
            routed_output = routed.predict(
                validation_arrays["initial"], validation_arrays["control"], 2,
                parameter_labels=labels, times=times, positions=positions,
            )
        reference = {key: reference_output[key].cpu().numpy() for key in ("states", "fields")}
        candidate = {key: routed_output[key].cpu().numpy() for key in ("states", "fields")}
        if reference_output["field_keys"] != routed_output["field_keys"]:
            raise ValueError(f"Field-key replay mismatch for seed {seed}")
        if list(reference_output["field_keys"]) != [(1, 2), (1, 4), (2, 2), (2, 4)]:
            raise ValueError(f"Unexpected cycle field ordering for seed {seed}: {reference_output['field_keys']}")
        slot_by_cycle = {cycle: slot for slot, (cycle, stage) in enumerate(reference_output["field_keys"])
                         if stage == 4}
        max_invariance["states"] = max(max_invariance["states"], _max_abs(reference["states"], candidate["states"]))
        max_invariance["sma_fields"] = max(max_invariance["sma_fields"], _max_abs(reference["fields"][:, :, 0], candidate["fields"][:, :, 0]))
        max_invariance["stage2_htf"] = max(max_invariance["stage2_htf"], _max_abs(reference["fields"][:, [0, 2], 1], candidate["fields"][:, [0, 2], 1]))
        max_invariance["field_entry_htf"] = max(max_invariance["field_entry_htf"], _max_abs(reference["fields"][:, :, 1, 0], candidate["fields"][:, :, 1, 0]))
        max_invariance["cycle1_stage4_htf"] = max(max_invariance["cycle1_stage4_htf"], _max_abs(reference["fields"][:, slot_by_cycle[1], 1], candidate["fields"][:, slot_by_cycle[1], 1]))
        per_seed[str(seed)] = {"parameter_groups": {}, "field_keys": [list(key) for key in reference_output["field_keys"]]}
        for label in screen.GROUPS:
            sample = labels.index(label)
            per_seed[str(seed)]["parameter_groups"][label] = {}
            for cycle in (1, 2):
                slot = slot_by_cycle[cycle]
                ref_metrics = _metrics(reference, truth, sample, slot)
                cand_metrics = _metrics(candidate, truth, sample, slot)
                per_seed[str(seed)]["parameter_groups"][label][f"cycle_{cycle}_stage4"] = {
                    "reference": ref_metrics,
                    "candidate": cand_metrics,
                    "relative_change": _relative(ref_metrics, cand_metrics),
                }
            change = per_seed[str(seed)]["parameter_groups"][label]["cycle_2_stage4"]["relative_change"]
            gates_by_seed[label][str(seed)] = {
                "late_improved": change["late_all_rmse_K"] < 0.0,
                "full_field_regression_within_5pct": change["all_all_rmse_K"] <= 0.05,
                "mid_regression_within_5pct": change["mid_all_rmse_K"] <= 0.05,
                "early_outer_regression_within_5pct": change["early_outer_outer_rmse_K"] <= 0.05,
            }

    invariance_passed = all(value <= screen.INVARIANCE_TOLERANCE for value in max_invariance.values())
    by_parameter = {}
    for label, seed_gates in gates_by_seed.items():
        by_parameter[label] = {
            **{key: all(row[key] for row in seed_gates.values()) for key in next(iter(seed_gates.values()))},
            "late_improved_seed_count": sum(row["late_improved"] for row in seed_gates.values()),
        }
    screen_passed = invariance_passed and all(
        values["late_improved"] and values["full_field_regression_within_5pct"] and
        values["mid_regression_within_5pct"] and values["early_outer_regression_within_5pct"]
        for values in by_parameter.values()
    )
    result = {
        "status": "completed_cycle_routed_parameter_time_gate_audit",
        "architecture": "Parameter-routed, time-gated HTF residual readouts applied from cycle 2 onward at stage 4; all earlier outputs use the joint SMA reference.",
        "parameter_labels": list(screen.GROUPS),
        "validation_case_count_by_parameter": {label: labels.count(label) for label in screen.GROUPS},
        "seeds": list(screen.SEEDS), "per_seed": per_seed,
        "invariance_max_abs": max_invariance,
        "gates": {"protected_outputs_exact": invariance_passed, "by_parameter": by_parameter,
                  "screen_passed": screen_passed, "candidate_promoted": False},
        "fresh_training_calls": 0, "fresh_solver_calls": 0,
        "historical_test_cases_read": False,
        "validation_limit": "One internal validation case per Parameter group. This two-cycle proxy does not establish third-cycle transfer or independent material generalization.",
        "data_sha256": data_hashes,
        "source_checkpoint_sha256": {
            "joint_sma_reference": {str(seed): sha(screen._sma_path(seed)) for seed in screen.SEEDS},
            "parameter_adapters": {label: {str(seed): sha(screen.DEFAULT_OUTPUT / branch / f"s{seed}/model.pt")
                                             for seed in screen.SEEDS}
                                   for branch, label in (("parameter_1_time_gated", "Parameter 1"),
                                                         ("parameter_2_time_gated", "Parameter 2"))},
        },
        "source_code_sha256": {
            "SciML/models/v13/parameter_routed_hro.py": sha(screen.ROOT / "SciML/models/v13/parameter_routed_hro.py"),
            "examples/audit_hro_parameter_cycle_routed_time_gate.py": sha(Path(__file__).resolve()),
        },
    }
    write(OUTPUT, result)
    summary_path = screen.DEFAULT_OUTPUT / "summary.json"
    screen_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    screen_summary["artifacts"][OUTPUT.relative_to(screen.DEFAULT_OUTPUT).as_posix()] = sha(OUTPUT)
    screen_summary["cycle_routed_audit"] = OUTPUT.name
    _write_json_replace(summary_path, screen_summary)
    return {"status": result["status"], "screen_passed": screen_passed,
            "late_improved_by_parameter": {label: values["late_improved_seed_count"] for label, values in by_parameter.items()},
            "protected_outputs_exact": invariance_passed, "candidate_promoted": False,
            "fresh_solver_calls": 0, "historical_test_cases_read": False}


def register_existing() -> dict:
    """Register the already-complete audit after its first summary-write failure."""
    if not OUTPUT.is_file():
        raise FileNotFoundError(f"No completed audit to register: {OUTPUT}")
    result = json.loads(OUTPUT.read_text(encoding="utf-8"))
    if result.get("status") != "completed_cycle_routed_parameter_time_gate_audit":
        raise ValueError("Existing cycle-routed audit is incomplete")
    if result.get("historical_test_cases_read") or result.get("fresh_solver_calls") != 0:
        raise ValueError("Existing audit violates the no-test/no-solver boundary")
    arrays, _, hashes = training_data()
    if result.get("data_sha256") != hashes:
        raise ValueError("Existing audit data snapshot is stale")
    recovery_path = screen.DEFAULT_OUTPUT / "cycle_routed_audit_registration_recovery.json"
    recovery = {
        "status": "recovered_cycle_routed_audit_registration",
        "original_failure": "Scientific audit JSON was complete, but the shared write helper used exclusive-create mode for an existing summary.json.",
        "repair": "Registered the existing audit output and retained the first failure record; no model training, physical solving, or score recomputation was performed.",
        "completed_audit": OUTPUT.name,
        "completed_audit_sha256": sha(OUTPUT),
        "repair_source_sha256": sha(Path(__file__).resolve()),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "historical_test_cases_read": False,
    }
    _write_json_replace(recovery_path, recovery)
    screen_summary_path = screen.DEFAULT_OUTPUT / "summary.json"
    screen_summary = json.loads(screen_summary_path.read_text(encoding="utf-8"))
    screen_summary["artifacts"][OUTPUT.relative_to(screen.DEFAULT_OUTPUT).as_posix()] = sha(OUTPUT)
    screen_summary[recovery_path.relative_to(screen.DEFAULT_OUTPUT).as_posix()] = sha(recovery_path)
    screen_summary["cycle_routed_audit"] = OUTPUT.name
    screen_summary["cycle_routed_audit_registration_recovery"] = recovery_path.name
    _write_json_replace(screen_summary_path, screen_summary)
    return {"status": recovery["status"], "audit_sha256": recovery["completed_audit_sha256"],
            "fresh_training_calls": 0, "fresh_solver_calls": 0,
            "historical_test_cases_read": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-existing", action="store_true")
    args = parser.parse_args()
    if args.register_existing:
        result = register_existing()
    else:
        if OUTPUT.exists():
            raise FileExistsError(f"Audit already exists; refusing to overwrite: {OUTPUT}")
        result = run()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

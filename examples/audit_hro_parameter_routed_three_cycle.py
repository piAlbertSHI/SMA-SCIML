"""Post-selection diagnostic of routed HTF heads on archived three-cycle data.

This is a descriptive replay only. The historical test cohort was opened by
earlier audits; this script does not train, select, promote, or call a solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import hro_parameter_time_gate_head_bank as screen
from .multicycle_multistep import ROOT, data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator
from SciML.models.v13.parameter_routed_hro import ParameterRoutedHRO


SEEDS = screen.SEEDS
REFERENCE_ROOT = ROOT / "evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3"
ADAPTER_ROOT = screen.DEFAULT_OUTPUT
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_parameter_routed_three_cycle_postselection_20261130_r1"
PARAMETER_FEATURES = {"Parameter 1": [1.0, 0.0], "Parameter 2": [0.0, 1.0]}
SOURCE_FILES = (
    "examples/audit_hro_parameter_routed_three_cycle.py",
    "examples/hro_parameter_time_gate_head_bank.py",
    "examples/multicycle_multistep.py",
    "SciML/models/v13/hierarchical_operator.py",
    "SciML/models/v13/parameter_routed_hro.py",
)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _fixed_cases(snapshot: dict) -> tuple[list[int], list[str]]:
    indices = np.flatnonzero((snapshot["split"] == "test") & (snapshot["cycles"] == 3)).tolist()
    if len(indices) != 2:
        raise ValueError(f"Expected two archived three-cycle cases, found {len(indices)}")
    labels = [screen._parameter_label(str(snapshot["case_ids"][index])) for index in indices]
    if set(labels) != set(screen.GROUPS) or len(set(labels)) != len(labels):
        raise ValueError(f"Expected one three-cycle case per Parameter group, found {labels}")
    return indices, labels


def _field_row(snapshot: dict, case_index: int, cycle: int) -> int:
    matches = np.flatnonzero(
        (snapshot["field_case_index"] == case_index)
        & (snapshot["field_cycle"] == cycle)
        & (snapshot["field_stage"] == 4)
    )
    if len(matches) != 1:
        raise ValueError(f"Expected one cycle-{cycle} stage-4 field for case index {case_index}")
    return int(matches[0])


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(prediction - truth))))


def _evaluate_seed(snapshot: dict, indices: list[int], labels: list[str], seed: int) -> dict:
    reference_path = REFERENCE_ROOT / f"s{seed}/model.pt"
    adapter_paths = {
        "Parameter 1": ADAPTER_ROOT / "parameter_1_time_gated" / f"s{seed}/model.pt",
        "Parameter 2": ADAPTER_ROOT / "parameter_2_time_gated" / f"s{seed}/model.pt",
    }
    reference = HierarchicalStateOperator.load(reference_path)
    routed = ParameterRoutedHRO(
        reference_path,
        adapter_paths,
        PARAMETER_FEATURES,
        first_routed_cycle=2,
        target_stage=4,
        invariance_tolerance=1e-12,
    )
    initial = torch.as_tensor(snapshot["initial"][indices], dtype=torch.float64)
    control = torch.as_tensor(snapshot["control"][indices], dtype=torch.float64)
    material_features = torch.as_tensor([PARAMETER_FEATURES[label] for label in labels], dtype=torch.float64)
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)

    with torch.no_grad():
        base = reference(
            initial, control, 3, times=times, positions=positions,
            material_features=material_features,
        )
        candidate = routed.predict(
            initial, control, 3, parameter_labels=labels, times=times, positions=positions,
        )

    if base["field_keys"] != candidate["field_keys"]:
        raise ValueError(f"Field-key replay mismatch for seed {seed}")
    if list(base["field_keys"]) != [
        (1, 2), (1, 4), (2, 2), (2, 4), (3, 2), (3, 4),
    ]:
        raise ValueError(f"Unexpected three-cycle field locations: {base['field_keys']}")

    field_slot = {key: slot for slot, key in enumerate(base["field_keys"])}
    base_states = base["states"].cpu().numpy()
    candidate_states = candidate["states"].cpu().numpy()
    base_fields = base["fields"].cpu().numpy()
    candidate_fields = candidate["fields"].cpu().numpy()
    max_differences = {
        "states": float(np.max(np.abs(base_states - candidate_states))),
        "sma_fields": float(np.max(np.abs(base_fields[:, :, 0] - candidate_fields[:, :, 0]))),
        "stage2_htf": float(np.max(np.abs(base_fields[:, [0, 2, 4], 1] - candidate_fields[:, [0, 2, 4], 1]))),
        "field_entry_htf": float(np.max(np.abs(base_fields[:, :, 1, 0] - candidate_fields[:, :, 1, 0]))),
        "cycle1_stage4_htf": float(np.max(np.abs(base_fields[:, field_slot[(1, 4)], 1] - candidate_fields[:, field_slot[(1, 4)], 1]))),
    }

    per_parameter = {}
    for case_position, (case_index, label) in enumerate(zip(indices, labels)):
        case_result = {
            "case_id_sha256": _sha_text(str(snapshot["case_ids"][case_index])),
            "cycles": {},
        }
        for cycle in (2, 3):
            slot = field_slot[(cycle, 4)]
            truth_row = _field_row(snapshot, case_index, cycle)
            truth = snapshot["field_truth"][truth_row, :, 1:, :]
            reference_field = base_fields[case_position, slot, :, 1:, :]
            candidate_field = candidate_fields[case_position, slot, :, 1:, :]
            metrics = {}
            for channel, name in enumerate(("sma_K", "htf_K")):
                reference_rmse = _rmse(reference_field[channel], truth[channel])
                candidate_rmse = _rmse(candidate_field[channel], truth[channel])
                metrics[name] = {
                    "reference_rmse_K": reference_rmse,
                    "candidate_rmse_K": candidate_rmse,
                    "relative_change": candidate_rmse / reference_rmse - 1.0 if reference_rmse else 0.0,
                }
            case_result["cycles"][f"cycle_{cycle}_stage4_future_field"] = metrics
        per_parameter[label] = case_result

    return {"parameter_groups": per_parameter, "invariance_max_abs": max_differences}


def _aggregate(rows: dict[str, dict]) -> dict:
    result = {}
    for label in screen.GROUPS:
        result[label] = {"case_count": 1, "cycles": {}}
        for cycle in (2, 3):
            key = f"cycle_{cycle}_stage4_future_field"
            result[label]["cycles"][key] = {}
            for metric in ("sma_K", "htf_K"):
                values = [row["parameter_groups"][label]["cycles"][key][metric] for row in rows.values()]
                reference_values = [value["reference_rmse_K"] for value in values]
                candidate_values = [value["candidate_rmse_K"] for value in values]
                result[label]["cycles"][key][metric] = {
                    "reference_mean_K": float(np.mean(reference_values)),
                    "reference_seed_sd_K": float(np.std(reference_values, ddof=1)),
                    "candidate_mean_K": float(np.mean(candidate_values)),
                    "candidate_seed_sd_K": float(np.std(candidate_values, ddof=1)),
                    "relative_change_of_means": float(np.mean(candidate_values) / np.mean(reference_values) - 1.0),
                    "seeds_improved": int(sum(c < r for c, r in zip(candidate_values, reference_values))),
                    "seed_values_reference_K": reference_values,
                    "seed_values_candidate_K": candidate_values,
                }
    return result


def _source_hashes() -> dict:
    return {name: sha(ROOT / name) for name in SOURCE_FILES}


def _checkpoint_hashes() -> dict:
    return {
        "joint_reference": {str(seed): sha(REFERENCE_ROOT / f"s{seed}/model.pt") for seed in SEEDS},
        "parameter_adapters": {
            label: {
                str(seed): sha(ADAPTER_ROOT / branch / f"s{seed}/model.pt")
                for seed in SEEDS
            }
            for label, branch in (
                ("Parameter 1", "parameter_1_time_gated"),
                ("Parameter 2", "parameter_2_time_gated"),
            )
        },
    }


def _run_replay(snapshot: dict, indices: list[int], labels: list[str]) -> tuple[dict, dict]:
    rows = {}
    max_invariance = {
        "states": 0.0,
        "sma_fields": 0.0,
        "stage2_htf": 0.0,
        "field_entry_htf": 0.0,
        "cycle1_stage4_htf": 0.0,
    }
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            row = _evaluate_seed(snapshot, indices, labels, seed)
            rows[str(seed)] = row
            for name, difference in row["invariance_max_abs"].items():
                max_invariance[name] = max(max_invariance[name], difference)
    return rows, max_invariance


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Preserve existing audit; choose a new directory: {output}")
    snapshot, provenance = data()
    indices, labels = _fixed_cases(snapshot)
    if len(indices) != 2 or set(labels) != set(screen.GROUPS):
        raise ValueError("The fixed three-cycle cohort no longer has one case per Parameter group")

    protocol = {
        "status": "written_before_parameter_routed_three_cycle_replay",
        "experiment": "hro_parameter_routed_three_cycle_postselection_20261130_r1",
        "comparison": "joint SMA reference versus the fixed Parameter-routed HTF readout",
        "cohort": "two archived three-cycle cases, one per Parameter group",
        "case_id_sha256_by_parameter": {
            label: _sha_text(str(snapshot["case_ids"][index])) for index, label in zip(indices, labels)
        },
        "metrics": "cycle-2 and cycle-3 stage-4 future-field RMSE; field-entry time is excluded",
        "seeds": list(SEEDS),
        "selection_recomputed": False,
        "candidate_promoted": False,
        "historical_test_cohort_opened_by_prior_audits": True,
        "sealed_test_cases_opened": True,
        "interpretation_limit": "Descriptive post-selection replay only; this previously opened two-case cohort is not independent validation and cannot promote or select the candidate.",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "data_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "data_provenance_sha256": provenance["snapshot_sha256"],
        "source_code_sha256": _source_hashes(),
        "source_checkpoint_sha256": _checkpoint_hashes(),
        "parameter_features": PARAMETER_FEATURES,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    output.mkdir(parents=True)
    _write_json(output / "protocol.json", protocol)
    rows, max_invariance = _run_replay(snapshot, indices, labels)
    aggregate = _aggregate(rows)
    summary = {
        "status": "completed_parameter_routed_three_cycle_postselection_diagnostic",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "historical_test_cohort_opened_by_prior_audits": True,
        "sealed_test_cases_opened": True,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "per_seed": rows,
        "aggregate": aggregate,
        "invariance_max_abs": max_invariance,
        "invariance_within_1e_12": all(value <= 1e-12 for value in max_invariance.values()),
        "candidate_decision": "retain_as_unpromoted_c2_candidate_pending_independent_multicycle_data",
    }
    _write_json(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "three_cycle_cases": len(indices),
        "seeds": len(SEEDS),
        "candidate_promoted": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "invariance_within_1e_12": summary["invariance_within_1e_12"],
        "aggregate": aggregate,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if protocol.get("selection_recomputed") or protocol.get("candidate_promoted"):
        raise ValueError("Post-selection replay cannot change model selection or promotion")
    snapshot, provenance = data()
    if sha(ROOT / "data/historical12_state.npz") != protocol["data_snapshot_sha256"]:
        raise ValueError("Historical snapshot changed")
    if provenance["snapshot_sha256"] != protocol["data_provenance_sha256"]:
        raise ValueError("Historical data provenance changed")
    if _source_hashes() != protocol["source_code_sha256"]:
        raise ValueError("Source code changed since the replay")
    if _checkpoint_hashes() != protocol["source_checkpoint_sha256"]:
        raise ValueError("Source checkpoint changed since the replay")
    indices, labels = _fixed_cases(snapshot)
    current_case_hashes = {label: _sha_text(str(snapshot["case_ids"][index])) for index, label in zip(indices, labels)}
    if current_case_hashes != protocol["case_id_sha256_by_parameter"]:
        raise ValueError("The fixed three-cycle cases changed")
    rows, max_invariance = _run_replay(snapshot, indices, labels)
    aggregate = _aggregate(rows)
    if rows != summary["per_seed"] or aggregate != summary["aggregate"]:
        raise ValueError("Three-cycle replay does not reproduce the saved scores")
    if max_invariance != summary["invariance_max_abs"]:
        raise ValueError("Three-cycle replay does not reproduce protected-output invariance")
    if summary.get("candidate_promoted") or summary.get("selection_recomputed"):
        raise ValueError("The candidate decision boundary was changed")
    return {
        "status": "verified_parameter_routed_three_cycle_postselection_diagnostic",
        "checkpoints_replayed": 9,
        "three_cycle_cases": len(indices),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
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

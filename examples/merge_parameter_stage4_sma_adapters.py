"""Merge the independently screened Parameter 1 and Parameter 2 SMA heads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .hro_internal_validation import VALIDATION_CASE_IDS, _case_subset, _predict, _score
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


SEEDS = (20261121, 20261122, 20261123)
PARAMETER_1_ROOT = ROOT / "evidence/local_studies/hro_parameter1_stage4_sma_distilled_adapter_20261130_r1"
PARAMETER_2_ROOT = ROOT / "evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1"
BASELINE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
BASELINE_CANDIDATE = "composite_projection_010"
PARAMETER_1_CANDIDATE = "parameter_1_stage4_sma_adapter_scale_010"
PARAMETER_2_CANDIDATE = "parameter_2_stage4_sma_adapter_scale_010"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r1"
INVARIANCE_TOLERANCE = 1e-12


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_paths(seed: int) -> tuple[Path, Path]:
    return (
        PARAMETER_1_ROOT / PARAMETER_1_CANDIDATE / f"s{seed}" / "model.pt",
        PARAMETER_2_ROOT / PARAMETER_2_CANDIDATE / f"s{seed}" / "model.pt",
    )


def _baseline_path(seed: int) -> Path:
    return BASELINE_ROOT / BASELINE_CANDIDATE / f"s{seed}" / "model.pt"


def _expert_key(key: str, expert_index: int) -> bool:
    return key.startswith(f"decoder.material_solid_stage_expert_residual_outputs.1.{expert_index}.")


def _merge_model(parameter_1_path: Path, parameter_2_path: Path, destination: Path, seed: int) -> dict:
    payload_1 = torch.load(parameter_1_path, weights_only=True)
    payload_2 = torch.load(parameter_2_path, weights_only=True)
    if payload_1["schema"] != payload_2["schema"]:
        raise ValueError("Source checkpoint schemas differ")
    config_1 = dict(payload_1["config"])
    config_2 = dict(payload_2["config"])
    # Older Parameter 1 checkpoints predate the explicit solid residual-scale
    # field.  The model config defaults that field to the fluid residual scale,
    # so compare the effective configurations before merging.
    config_1.setdefault("decoder_solid_residual_scale", config_1.get("decoder_fluid_residual_scale"))
    config_2.setdefault("decoder_solid_residual_scale", config_2.get("decoder_fluid_residual_scale"))
    if config_1 != config_2:
        raise ValueError("Source checkpoint configurations differ")
    if set(payload_1["weights"]) != set(payload_2["weights"]):
        raise ValueError("Source checkpoint parameter sets differ")

    merged = {key: value.clone() for key, value in payload_1["weights"].items()}
    shared_differences = []
    for key in merged:
        if _expert_key(key, 0):
            continue
        if _expert_key(key, 1):
            merged[key] = payload_2["weights"][key].clone()
            continue
        if not torch.equal(payload_1["weights"][key], payload_2["weights"][key]):
            shared_differences.append(key)
    if shared_differences:
        raise ValueError(f"Shared backbone differs between source candidates: {shared_differences[:3]}")

    model = HierarchicalStateOperator.load(parameter_1_path)
    model.load_state_dict(merged)
    model.eval()
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination, metadata={
        "status": "merged_parameter_specific_stage4_sma_adapters",
        "seed": int(seed),
        "parameter_labels": {"parameter_1": "Parameter 1", "parameter_2": "Parameter 2"},
        "source_parameter_1_sha256": _sha(parameter_1_path),
        "source_parameter_2_sha256": _sha(parameter_2_path),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    })
    return {
        "seed": int(seed),
        "parameter_1_source_sha256": _sha(parameter_1_path),
        "parameter_2_source_sha256": _sha(parameter_2_path),
        "merged_model_sha256": _sha(destination),
        "shared_backbone_exact": True,
        "parameter_1_head_source": "Parameter 1 candidate",
        "parameter_2_head_source": "Parameter 2 candidate",
    }


def _late_metrics(prediction: dict, arrays: dict, case_ids: list[str]) -> dict:
    truth = arrays["fields"].numpy()
    predicted = prediction["fields"]
    late = np.linspace(0.0, 1.0, truth.shape[3]) >= 0.60
    metrics = {}
    for material, label in (("recA", "parameter_1"), ("recAS", "parameter_2")):
        use = np.asarray([("_recas_" in case_id.lower()) == (material == "recAS") for case_id in case_ids])
        metrics[f"{label}_late_sma_K"] = float(np.sqrt(np.mean(np.square(
            predicted[use, 3, 0, late, :] - truth[use, 3, 0, late, :]))))
        metrics[f"{label}_late_htf_K"] = float(np.sqrt(np.mean(np.square(
            predicted[use, 3, 1, late, :] - truth[use, 3, 1, late, :]))))
    return metrics


def _merge_validation(model: HierarchicalStateOperator, parameter_1: HierarchicalStateOperator,
                      parameter_2: HierarchicalStateOperator, arrays: dict, case_ids: list[str]) -> dict:
    prediction = _predict(model, arrays, case_ids)
    prediction_1 = _predict(parameter_1, arrays, case_ids)
    prediction_2 = _predict(parameter_2, arrays, case_ids)
    use_1 = np.asarray(["_recas_" not in case_id.lower() for case_id in case_ids])
    use_2 = ~use_1
    own_parameter_1 = float(np.max(np.abs(
        prediction["fields"][use_1] - prediction_1["fields"][use_1])))
    own_parameter_2 = float(np.max(np.abs(
        prediction["fields"][use_2] - prediction_2["fields"][use_2])))
    state_from_1 = float(np.max(np.abs(prediction["states"] - prediction_1["states"])))
    state_from_2 = float(np.max(np.abs(prediction["states"] - prediction_2["states"])))
    return {
        "score": _score(model, arrays, case_ids),
        "late_proxy": _late_metrics(prediction, arrays, case_ids),
        "invariance": {
            "parameter_1_field_max_abs": own_parameter_1,
            "parameter_2_field_max_abs": own_parameter_2,
            "state_vs_parameter_1_max_abs": state_from_1,
            "state_vs_parameter_2_max_abs": state_from_2,
        },
    }


def _records_close(expected: object, actual: object, tolerance: float = 1e-12) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected) == set(actual) and all(
            _records_close(expected[key], actual[key], tolerance) for key in expected)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _records_close(left, right, tolerance) for left, right in zip(expected, actual))
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=tolerance)
    return expected == actual


def _aggregate(rows: list[dict]) -> dict:
    keys = tuple(rows[0]["late_proxy"])
    late = {
        key: {"mean": float(np.mean([row["late_proxy"][key] for row in rows])),
              "sd": float(np.std([row["late_proxy"][key] for row in rows], ddof=1)),
              "values": [row["late_proxy"][key] for row in rows], "seeds": list(SEEDS)}
        for key in keys
    }
    return {"late_proxy": late, "rows": rows}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new joint adapter directory: {output}")
    arrays, all_ids, data_hashes = training_data()
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_parameter_joint_adapter_merge",
        "experiment": "hro_parameter_joint_stage4_sma_adapter_20261130_r1",
        "parameter_labels": ["Parameter 1", "Parameter 2"],
        "source_candidates": {
            "parameter_1": PARAMETER_1_CANDIDATE,
            "parameter_2": PARAMETER_2_CANDIDATE,
            "baseline": BASELINE_CANDIDATE,
        },
        "seeds": list(SEEDS),
        "merge_rule": "copy the Parameter 1 expert head from the Parameter 1 candidate and the Parameter 2 expert head from the Parameter 2 candidate; require exact shared-backbone equality",
        "data_sha256": data_hashes,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "source_code_sha256": {"examples/merge_parameter_stage4_sma_adapters.py": _sha(Path(__file__))},
        "baseline_checkpoint_sha256": {str(seed): _sha(_baseline_path(seed)) for seed in SEEDS},
    }
    write(output / "protocol.json", protocol)
    rows = []
    branch_records = []
    for seed in SEEDS:
        source_1, source_2 = _source_paths(seed)
        destination = output / f"s{seed}" / "model.pt"
        record = _merge_model(source_1, source_2, destination, seed)
        parameter_1 = HierarchicalStateOperator.load(source_1)
        parameter_2 = HierarchicalStateOperator.load(source_2)
        joint = HierarchicalStateOperator.load(destination)
        validation = _merge_validation(joint, parameter_1, parameter_2, validation_arrays, list(VALIDATION_CASE_IDS))
        if any(value > INVARIANCE_TOLERANCE for value in validation["invariance"].values()):
            raise ValueError(f"Merged head invariance failed for seed {seed}: {validation['invariance']}")
        write(output / f"s{seed}" / "validation.json", validation)
        branch_records.append(record)
        rows.append(validation)
    aggregate = _aggregate(rows)
    control_rows = []
    for seed in SEEDS:
        control = HierarchicalStateOperator.load(_baseline_path(seed))
        prediction = _predict(control, validation_arrays, list(VALIDATION_CASE_IDS))
        control_rows.append({"score": _score(control, validation_arrays, list(VALIDATION_CASE_IDS)),
                             "late_proxy": _late_metrics(prediction, validation_arrays, list(VALIDATION_CASE_IDS))})
    control_aggregate = _aggregate(control_rows)
    gates = {}
    for material, label in (("recA", "parameter_1"), ("recAS", "parameter_2")):
        target_key = f"{label}_late_sma_K"
        control_values = control_aggregate["late_proxy"][target_key]["values"]
        joint_values = aggregate["late_proxy"][target_key]["values"]
        gates[f"{label}_late_sma_improved_each_seed"] = all(
            joint < control for joint, control in zip(joint_values, control_values))
    gates["parameter_1_own_head_exact"] = all(
        row["invariance"]["parameter_1_field_max_abs"] <= INVARIANCE_TOLERANCE for row in rows)
    gates["parameter_2_own_head_exact"] = all(
        row["invariance"]["parameter_2_field_max_abs"] <= INVARIANCE_TOLERANCE for row in rows)
    gates["shared_state_exact"] = all(
        max(row["invariance"]["state_vs_parameter_1_max_abs"],
            row["invariance"]["state_vs_parameter_2_max_abs"]) <= INVARIANCE_TOLERANCE for row in rows)
    gates["passed"] = all(gates.values())
    summary = {
        "status": "completed_parameter_joint_stage4_sma_adapter_merge",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "candidate_promoted": False,
        "control": control_aggregate,
        "control_source": "shared baseline composite_projection_010",
        "joint": aggregate,
        "gates": gates,
        "branch_records": branch_records,
        "artifacts": {path.relative_to(output).as_posix(): _sha(path)
                       for path in sorted(output.rglob("*"))
                       if path.is_file() and path.name != "summary.json"},
    }
    write(output / "summary.json", summary)
    return {"status": summary["status"], "passed": gates["passed"], "fresh_training_calls": 0,
            "fresh_solver_calls": 0}


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if _sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, data_hashes = training_data()
    if protocol["data_sha256"] != data_hashes:
        raise ValueError("Training snapshot changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    rows = []
    for seed in SEEDS:
        source_1, source_2 = _source_paths(seed)
        joint = HierarchicalStateOperator.load(output / f"s{seed}" / "model.pt")
        replay = _merge_validation(joint, HierarchicalStateOperator.load(source_1),
                                    HierarchicalStateOperator.load(source_2),
                                    validation_arrays, list(VALIDATION_CASE_IDS))
        saved = json.loads((output / f"s{seed}" / "validation.json").read_text(encoding="utf-8"))
        if not _records_close(saved, replay):
            raise ValueError(f"Joint validation replay mismatch: {seed}")
        rows.append(replay)
    aggregate = _aggregate(rows)
    if not _records_close(aggregate, summary["joint"]):
        raise ValueError("Joint aggregate mismatch")
    if not summary["gates"].get("passed", False):
        raise ValueError("Joint merge gate is not passed")
    if summary["fresh_training_calls"] or summary["fresh_solver_calls"]:
        raise ValueError("Joint merge must not train or call the solver")
    return {"status": "verified_parameter_joint_stage4_sma_adapter_merge",
            "checkpoint_replays": len(SEEDS), "scores_recomputed": True,
            "fresh_training_calls": 0, "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

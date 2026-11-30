"""Audit transition and persistent-memory causes of the c3s4 HTF tail.

This is a checkpoint-only historical diagnostic.  It measures objective
gradient alignment in the recurrence, memory modulation and stage-specific
transition heads, then replays the two fixed three-cycle test cases with
controlled memory resets at the third-cycle restart.  No optimizer update,
candidate selection, physical-solver call or checkpoint modification is
performed.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .multicycle_multistep import ROOT, data, write
from SciML.models.v12.learning_historical_rollout import BLOCKS
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


EXPERIMENT_NAME = "hro_c3s4_transition_memory_audit_20261130_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_c3s4_transition_memory_audit_20261130_r4"
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
SOURCE_BRANCH = "composite_projection_010"
SEEDS = (20261121, 20261122, 20261123)
TIME_COUNT = 50
POSITION_COUNT = 101
RESET_MODES = (
    "persistent",
    "reset_before_cycle3_stage5",
    "reset_after_cycle3_stage5",
    "reset_before_cycle3_stage2",
    "reset_before_cycle3_stage3",
    "reset_before_cycle3_stage4",
)
TARGET_GROUPS = (
    "recurrence",
    "memory_projection",
    "memory_film",
    "transitions.1",
    "transitions.2",
    "transitions.3",
    "transitions.4",
    "transitions.5",
)


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _material_features(case_ids: list[str], model: HierarchicalStateOperator) -> torch.Tensor | None:
    config = model.config
    needs = (
        config.material_context
        or config.material_stage4_residual_head
        or config.decoder_material_fluid_stage_residual_head
        or config.decoder_material_fluid_stage_expert_residual_head
    )
    if not needs:
        return None
    return torch.tensor(
        [
            [0.0, 1.0] if _material(case_id) == "recAS" else [1.0, 0.0]
            for case_id in case_ids
        ],
        dtype=torch.float64,
    )


def _fixed_rows(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fixed = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    if len(fixed) != 2:
        raise ValueError("The fixed three-cycle historical cohort changed")
    state_rows = np.flatnonzero(
        np.isin(d["case_index"], fixed)
        & (d["cycle"] == 3)
        & (d["stage"] == 4)
    )
    field_rows = np.flatnonzero(
        np.isin(d["field_case_index"], fixed)
        & (d["field_cycle"] == 3)
        & (d["field_stage"] == 4)
    )
    if d["case_index"][state_rows].tolist() != fixed.tolist():
        raise ValueError("c3s4 state row order is not aligned with fixed cases")
    if d["field_case_index"][field_rows].tolist() != fixed.tolist():
        raise ValueError("c3s4 field row order is not aligned with fixed cases")
    return fixed, state_rows, field_rows


def _parameter_groups(model: HierarchicalStateOperator) -> tuple[list[tuple[str, torch.nn.Parameter]], dict[str, list[int]]]:
    selected: list[tuple[str, torch.nn.Parameter]] = []
    groups: dict[str, list[int]] = {name: [] for name in TARGET_GROUPS}
    for name, parameter in model.named_parameters():
        group = next((prefix for prefix in TARGET_GROUPS if name == prefix or name.startswith(prefix + ".")), None)
        if group is None:
            continue
        index = len(selected)
        selected.append((name, parameter))
        groups[group].append(index)
    if not selected or any(not groups[group] for group in TARGET_GROUPS):
        missing = [group for group in TARGET_GROUPS if not groups[group]]
        raise ValueError(f"Selected parameter groups are incomplete: {missing}")
    return selected, groups


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left_norm = float(torch.linalg.vector_norm(left))
    right_norm = float(torch.linalg.vector_norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    return float(torch.dot(left, right) / (left_norm * right_norm))


def _objective_gradients(
    model: HierarchicalStateOperator,
    d: dict[str, np.ndarray],
    fixed: np.ndarray,
    state_rows: np.ndarray,
    field_rows: np.ndarray,
) -> dict:
    model.eval()
    named_parameters, groups = _parameter_groups(model)
    parameters = [parameter for _, parameter in named_parameters]
    times = torch.linspace(0.0, 1.0, TIME_COUNT, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, POSITION_COUNT, dtype=torch.float64)
    initial = torch.from_numpy(d["initial"][fixed])
    control = torch.from_numpy(d["control"][fixed])
    case_ids = [str(d["case_ids"][index]) for index in fixed]
    material_features = _material_features(case_ids, model)
    prediction = model(
        initial,
        control,
        3,
        times=times,
        positions=positions,
        material_features=material_features,
    )
    if prediction["field_keys"] != [(1, 2), (1, 4), (2, 2), (2, 4), (3, 2), (3, 4)]:
        raise ValueError("Unexpected decoded field order")
    state_index = prediction["keys"].index((3, 4))
    field_index = prediction["field_keys"].index((3, 4))
    state_error = (prediction["states"][:, state_index] - torch.from_numpy(d["after"][state_rows])) / model.feature_scale[:515]
    htf_error = (
        prediction["fields"][:, field_index, 1] - torch.from_numpy(d["field_truth"][field_rows, 1])
    ) / model.decoder.field_scale[1]
    time_values = times.detach().numpy()
    position_values = positions.detach().numpy()
    future = torch.as_tensor(time_values > 0.0)
    early = torch.as_tensor((time_values >= 1.0 / 49.0) & (time_values <= 0.20))
    mid = torch.as_tensor((time_values > 0.20) & (time_values <= 0.60))
    late = torch.as_tensor(time_values >= 0.60)
    outer = torch.as_tensor(position_values >= 0.80)
    material_masks = {
        "recA": torch.as_tensor([_material(case_id) == "recA" for case_id in case_ids]),
        "recAS": torch.as_tensor([_material(case_id) == "recAS" for case_id in case_ids]),
    }
    objectives = {
        "c3s4_state": state_error.square().mean(),
        "c3s4_htf_future": htf_error[:, future, :].square().mean(),
        "c3s4_htf_entry": htf_error[:, 0, :].square().mean(),
        "c3s4_htf_early_outer": htf_error[:, early, :][:, :, outer].square().mean(),
        "c3s4_htf_mid": htf_error[:, mid, :].square().mean(),
        "c3s4_htf_late": htf_error[:, late, :].square().mean(),
        "c3s4_recA_htf_future": htf_error[material_masks["recA"]][:, future, :].square().mean(),
        "c3s4_recAS_htf_future": htf_error[material_masks["recAS"]][:, future, :].square().mean(),
        "c3s4_recAS_htf_late": htf_error[material_masks["recAS"]][:, late, :].square().mean(),
    }
    gradients: dict[str, dict[str, torch.Tensor]] = {}
    names = list(objectives)
    for index, (name, objective) in enumerate(objectives.items()):
        values = torch.autograd.grad(
            objective,
            parameters,
            retain_graph=index < len(names) - 1,
            allow_unused=True,
        )
        gradients[name] = {}
        for group, indices in groups.items():
            pieces = [values[item] for item in indices if values[item] is not None]
            gradients[name][group] = (
                torch.cat([piece.reshape(-1) for piece in pieces])
                if pieces
                else torch.zeros(1, dtype=torch.float64)
            )
    relation_pairs = {
        "entry_vs_future": ("c3s4_htf_entry", "c3s4_htf_future"),
        "early_outer_vs_future": ("c3s4_htf_early_outer", "c3s4_htf_future"),
        "mid_vs_future": ("c3s4_htf_mid", "c3s4_htf_future"),
        "late_vs_future": ("c3s4_htf_late", "c3s4_htf_future"),
        "recA_future_vs_recAS_future": (
            "c3s4_recA_htf_future",
            "c3s4_recAS_htf_future",
        ),
        "state_vs_recAS_late": ("c3s4_state", "c3s4_recAS_htf_late"),
    }
    relations = {
        relation: {
            group: _cosine(gradients[left][group], gradients[right][group])
            for group in TARGET_GROUPS
        }
        for relation, (left, right) in relation_pairs.items()
    }
    return {
        "losses": {name: float(value.detach()) for name, value in objectives.items()},
        "gradient_l2": {
            name: {group: float(torch.linalg.vector_norm(value)) for group, value in values.items()}
            for name, values in gradients.items()
        },
        "relations": relations,
    }


def _step_material(model: HierarchicalStateOperator, case_id: str) -> torch.Tensor | None:
    features = _material_features([case_id], model)
    return None if features is None else features


def _rollout_case(
    model: HierarchicalStateOperator,
    initial: np.ndarray,
    control: np.ndarray,
    case_id: str,
    mode: str,
    times: torch.Tensor,
    positions: torch.Tensor,
) -> dict:
    state = torch.from_numpy(initial[None])
    control_tensor = torch.from_numpy(control[None])
    memory = None
    material_features = _step_material(model, case_id)
    c3s4_state = None
    c3s4_field = None
    memory_l2: dict[str, float] = {}
    with torch.no_grad():
        for cycle in range(1, 4):
            stages = ([5] if cycle > 1 else []) + [1, 2, 3, 4]
            for stage in stages:
                if mode == "reset_before_cycle3_stage5" and cycle == 3 and stage == 5:
                    memory = state.new_zeros((1, model.config.memory_size))
                if mode == "reset_after_cycle3_stage5" and cycle == 3 and stage == 1:
                    memory = state.new_zeros((1, model.config.memory_size))
                if mode == "reset_before_cycle3_stage2" and cycle == 3 and stage == 2:
                    memory = state.new_zeros((1, model.config.memory_size))
                if mode == "reset_before_cycle3_stage3" and cycle == 3 and stage == 3:
                    memory = state.new_zeros((1, model.config.memory_size))
                if mode == "reset_before_cycle3_stage4" and cycle == 3 and stage == 4:
                    memory = state.new_zeros((1, model.config.memory_size))
                decode = cycle == 3 and stage == 4
                result = model.step(
                    state,
                    control_tensor,
                    stage,
                    memory=memory,
                    times=times if decode else None,
                    positions=positions if decode else None,
                    material_features=material_features,
                )
                state, memory = result["state"], result["memory"]
                if cycle == 3:
                    memory_l2[f"c3s{stage}"] = float(torch.linalg.vector_norm(memory))
                if decode:
                    c3s4_state = state[0].detach().cpu().numpy()
                    c3s4_field = result["field"][0].detach().cpu().numpy()
    if c3s4_state is None or c3s4_field is None:
        raise RuntimeError("c3s4 capture was not produced")
    return {
        "state": c3s4_state,
        "field": c3s4_field,
        "memory_l2": memory_l2,
    }


def _metrics(
    state: np.ndarray,
    field: np.ndarray,
    d: dict[str, np.ndarray],
    state_row: int,
    field_row: int,
) -> dict:
    state_truth = d["after"][state_row]
    field_truth = d["field_truth"][field_row]
    time_values = np.linspace(0.0, 1.0, field.shape[1])
    position_values = np.linspace(0.0, 1.0, field.shape[2])
    future = time_values > 0.0
    early = (time_values >= 1.0 / 49.0) & (time_values <= 0.20)
    mid = (time_values > 0.20) & (time_values <= 0.60)
    late = time_values >= 0.60
    outer = position_values >= 0.80
    result = {
        "state_rmse": float(np.sqrt(np.mean(np.square(state - state_truth)))),
        "field_sma_future_rmse_K": float(np.sqrt(np.mean(np.square(field[0, future] - field_truth[0, future])))),
        "field_htf_future_rmse_K": float(np.sqrt(np.mean(np.square(field[1, future] - field_truth[1, future])))),
        "field_htf_entry_rmse_K": float(np.sqrt(np.mean(np.square(field[1, 0] - field_truth[1, 0])))),
        "field_htf_early_outer_rmse_K": float(
            np.sqrt(np.mean(np.square(field[1][early][:, outer] - field_truth[1][early][:, outer])))
        ),
        "field_htf_mid_rmse_K": float(
            np.sqrt(np.mean(np.square(field[1][mid] - field_truth[1][mid])))
        ),
        "field_htf_late_rmse_K": float(
            np.sqrt(np.mean(np.square(field[1][late] - field_truth[1][late])))
        ),
        "state_block_rmse": {},
    }
    for name, sl in BLOCKS.items():
        result["state_block_rmse"][name] = float(np.sqrt(np.mean(np.square(state[sl] - state_truth[sl]))))
    return result


def _aggregate_rollouts(rows: list[dict]) -> dict:
    output: dict[str, dict] = {}
    for mode in RESET_MODES:
        selected = [row for row in rows if row["mode"] == mode]
        output[mode] = {"case_count": len(selected), "metrics": {}, "memory_l2": {}}
        metric_names = [name for name in selected[0]["metrics"] if name != "state_block_rmse"]
        for name in metric_names:
            values = np.asarray([row["metrics"][name] for row in selected], dtype=float)
            output[mode]["metrics"][name] = {
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "values": values.tolist(),
            }
        blocks = selected[0]["metrics"]["state_block_rmse"]
        for name in blocks:
            values = np.asarray([row["metrics"]["state_block_rmse"][name] for row in selected], dtype=float)
            output[mode].setdefault("state_block_rmse", {})[name] = {
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "values": values.tolist(),
            }
        for stage in selected[0]["memory_l2"]:
            values = np.asarray([row["memory_l2"][stage] for row in selected], dtype=float)
            output[mode]["memory_l2"][stage] = {
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "values": values.tolist(),
            }
        output[mode]["by_material"] = {}
        for material in ("recA", "recAS"):
            material_rows = [row for row in selected if row["material"] == material]
            material_result = {"case_count": len(material_rows), "metrics": {}}
            for name in metric_names:
                values = np.asarray([row["metrics"][name] for row in material_rows], dtype=float)
                material_result["metrics"][name] = {
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "values": values.tolist(),
                }
            output[mode]["by_material"][material] = material_result
    persistent = output["persistent"]["metrics"]
    for mode in RESET_MODES[1:]:
        output[mode]["delta_vs_persistent"] = {}
        for name, row in output[mode]["metrics"].items():
            base = persistent[name]["mean"]
            output[mode]["delta_vs_persistent"][name] = {
                "absolute": float(row["mean"] - base),
                "relative": float((row["mean"] - base) / max(abs(base), np.finfo(float).eps)),
            }
        output[mode]["delta_vs_persistent_by_material"] = {}
        for material in ("recA", "recAS"):
            output[mode]["delta_vs_persistent_by_material"][material] = {}
            baseline = output["persistent"]["by_material"][material]["metrics"]
            candidate = output[mode]["by_material"][material]["metrics"]
            for name, row in candidate.items():
                base = baseline[name]["mean"]
                output[mode]["delta_vs_persistent_by_material"][material][name] = {
                    "absolute": float(row["mean"] - base),
                    "relative": float((row["mean"] - base) / max(abs(base), np.finfo(float).eps)),
                }
    return output


def _validate_inputs() -> dict:
    d, provenance = data()
    fixed, state_rows, field_rows = _fixed_rows(d)
    source_protocol_path = SOURCE_ROOT / "protocol.json"
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    if source_protocol.get("experiment") != "hro_composite_late_field_screen_20261127_r1":
        raise ValueError("Unexpected source protocol")
    if source_protocol.get("candidates", {}).get(SOURCE_BRANCH) != 0.1:
        raise ValueError("Unexpected composite source branch")
    if source_protocol.get("sealed_test_cases_opened") is not False:
        raise ValueError("Source protocol opened sealed historical cases")
    if source_protocol.get("fresh_solver_calls") != 0:
        raise ValueError("Source protocol records physical solver calls")
    model_paths = {
        str(seed): SOURCE_ROOT / SOURCE_BRANCH / f"s{seed}" / "model.pt"
        for seed in SEEDS
    }
    for path in model_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return {
        "data": d,
        "provenance": provenance,
        "fixed": fixed,
        "state_rows": state_rows,
        "field_rows": field_rows,
        "source_protocol": source_protocol,
        "source_protocol_path": source_protocol_path,
        "model_paths": model_paths,
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new transition-memory audit directory")
    inputs = _validate_inputs()
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_hro_c3s4_transition_memory_audit",
        "experiment": EXPERIMENT_NAME,
        "source_run": str(SOURCE_ROOT.relative_to(ROOT)).replace("\\", "/"),
        "source_branch": SOURCE_BRANCH,
        "seeds": list(SEEDS),
        "fixed_three_cycle_case_ids": inputs["data"]["case_ids"][inputs["fixed"]].tolist(),
        "query": {
            "cycle": 3,
            "stage": 4,
            "field_channel": "HTF",
            "time_count": TIME_COUNT,
            "position_count": POSITION_COUNT,
            "early_interval": [1.0 / 49.0, 0.20],
            "mid_interval": [0.20, 0.60],
            "late_interval": [0.60, 1.00],
            "outer_interval": [0.80, 1.00],
        },
        "gradient_groups": list(TARGET_GROUPS),
        "reset_modes": list(RESET_MODES),
        "method": "checkpoint-only autograd plus controlled third-cycle memory-reset replay",
        "data_snapshot_sha256": inputs["provenance"]["snapshot_sha256"],
        "source_protocol_sha256": sha(inputs["source_protocol_path"]),
        "checkpoint_sha256": {
            seed: sha(path) for seed, path in inputs["model_paths"].items()
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "sealed_test_cases_opened": True,
        "interpretation_limit": (
            "This is a local historical attribution audit.  Gradient alignment and reset deltas "
            "do not establish causal generalization or authorize a model promotion."
        ),
        "source_code_sha256": {
            "examples/audit_hro_c3s4_transition_memory.py": sha(Path(__file__)),
            "SciML/models/v13/hierarchical_operator.py": sha(
                ROOT / "SciML/models/v13/hierarchical_operator.py"
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    write(output / "protocol.json", protocol)
    gradient_rows = []
    rollout_rows = []
    times = torch.linspace(0.0, 1.0, TIME_COUNT, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, POSITION_COUNT, dtype=torch.float64)
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for seed in SEEDS:
            model_path = inputs["model_paths"][str(seed)]
            model = HierarchicalStateOperator.load(model_path)
            gradient = _objective_gradients(
                model,
                inputs["data"],
                inputs["fixed"],
                inputs["state_rows"],
                inputs["field_rows"],
            )
            gradient.update({"seed": int(seed), "checkpoint_sha256": sha(model_path)})
            gradient_rows.append(gradient)
            model.eval()
            for case_offset, case_index in enumerate(inputs["fixed"]):
                case_id = str(inputs["data"]["case_ids"][case_index])
                for mode in RESET_MODES:
                    replay = _rollout_case(
                        model,
                        inputs["data"]["initial"][case_index],
                        inputs["data"]["control"][case_index],
                        case_id,
                        mode,
                        times,
                        positions,
                    )
                    rollout_rows.append(
                        {
                            "seed": int(seed),
                            "case_id": case_id,
                            "material": _material(case_id),
                            "mode": mode,
                            "metrics": _metrics(
                                replay["state"],
                                replay["field"],
                                inputs["data"],
                                int(inputs["state_rows"][case_offset]),
                                int(inputs["field_rows"][case_offset]),
                            ),
                            "memory_l2": replay["memory_l2"],
                        }
                    )
    # The persistent custom replay must be exactly the same as the public model forward.
    exact_replay = []
    for row in rollout_rows:
        if row["mode"] != "persistent":
            continue
        seed = row["seed"]
        case_index = next(
            index for index in inputs["fixed"]
            if str(inputs["data"]["case_ids"][index]) == row["case_id"]
        )
        model = HierarchicalStateOperator.load(inputs["model_paths"][str(seed)])
        material_features = _material_features([row["case_id"]], model)
        with torch.no_grad():
            prediction = model(
                torch.from_numpy(inputs["data"]["initial"][case_index : case_index + 1]),
                torch.from_numpy(inputs["data"]["control"][case_index : case_index + 1]),
                3,
                times=times,
                positions=positions,
                material_features=material_features,
            )
        state = prediction["states"][0, prediction["keys"].index((3, 4))].numpy()
        field = prediction["fields"][0, prediction["field_keys"].index((3, 4))].numpy()
        custom = next(
            replay for replay in rollout_rows
            if replay["seed"] == seed and replay["case_id"] == row["case_id"] and replay["mode"] == "persistent"
        )
        # Recompute the tensors for the exact comparison without exposing them in the report.
        custom_replay = _rollout_case(
            model,
            inputs["data"]["initial"][case_index],
            inputs["data"]["control"][case_index],
            row["case_id"],
            "persistent",
            times,
            positions,
        )
        exact_replay.append(
            {
                "seed": seed,
                "case_id": row["case_id"],
                "state_max_abs": float(np.max(np.abs(custom_replay["state"] - state))),
                "field_max_abs": float(np.max(np.abs(custom_replay["field"] - field))),
            }
        )
    result = {
        "status": "completed_hro_c3s4_transition_memory_audit",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "sealed_test_cases_opened": True,
        "gradient_rows": gradient_rows,
        "rollout_rows": rollout_rows,
        "rollout_aggregate": _aggregate_rollouts(rollout_rows),
        "persistent_replay_exactness": exact_replay,
        "persistent_replay_max_abs_state": max(item["state_max_abs"] for item in exact_replay),
        "persistent_replay_max_abs_field": max(item["field_max_abs"] for item in exact_replay),
        "interpretation": {
            "stage_restart_reset": (
                "reset_before_cycle3_stage5 removes the memory entering the explicit restart transition"
            ),
            "post_restart_reset": (
                "reset_after_cycle3_stage5 preserves stage-5 restart output but removes memory entering cycle-3 stage 1"
            ),
            "stage4_reset": (
                "reset_before_cycle3_stage4 isolates memory entering the endpoint exchange stage"
            ),
            "intermediate_stage_resets": (
                "reset_before_cycle3_stage2 and reset_before_cycle3_stage3 isolate memory entering the corresponding transitions"
            ),
        },
    }
    write(output / "results.json", result)
    audit = {
        "status": result["status"],
        "protocol_sha256": sha(output / "protocol.json"),
        "results_sha256": sha(output / "results.json"),
        "checkpoint_count": len(SEEDS),
        "rollout_count": len(rollout_rows),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "sealed_test_cases_opened": True,
    }
    write(output / "audit.json", audit)
    return {
        "status": result["status"],
        "checkpoint_count": len(SEEDS),
        "rollout_count": len(rollout_rows),
        "persistent_replay_max_abs_state": result["persistent_replay_max_abs_state"],
        "persistent_replay_max_abs_field": result["persistent_replay_max_abs_field"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def _same_value(left, right, path: str = "root") -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise ValueError(f"Replay keys differ at {path}")
        for key in left:
            _same_value(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise ValueError(f"Replay lengths differ at {path}")
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _same_value(left_item, right_item, f"{path}[{index}]")
        return
    if left is None or right is None:
        if left is not right:
            raise ValueError(f"Replay null value differs at {path}")
        return
    if isinstance(left, bool) or isinstance(right, bool):
        if left is not right:
            raise ValueError(f"Replay boolean differs at {path}")
        return
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if not np.isclose(float(left), float(right), rtol=0.0, atol=1e-12):
            raise ValueError(f"Replay numeric value differs at {path}: {left} vs {right}")
        return
    if left != right:
        raise ValueError(f"Replay value differs at {path}")


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    result = json.loads((output / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if protocol["status"] != "written_before_hro_c3s4_transition_memory_audit":
        raise ValueError("Unexpected protocol status")
    if result["status"] != "completed_hro_c3s4_transition_memory_audit":
        raise ValueError("Unexpected result status")
    if audit["protocol_sha256"] != sha(output / "protocol.json"):
        raise ValueError("Protocol hash mismatch")
    if audit["results_sha256"] != sha(output / "results.json"):
        raise ValueError("Result hash mismatch")
    inputs = _validate_inputs()
    if protocol["data_snapshot_sha256"] != inputs["provenance"]["snapshot_sha256"]:
        raise ValueError("Data snapshot changed")
    source_path = ROOT / "examples/audit_hro_c3s4_transition_memory.py"
    if protocol["source_code_sha256"].get("examples/audit_hro_c3s4_transition_memory.py") != sha(source_path):
        raise ValueError("Audit source code changed after the registered run")
    model_source = ROOT / "SciML/models/v13/hierarchical_operator.py"
    if protocol["source_code_sha256"].get("SciML/models/v13/hierarchical_operator.py") != sha(model_source):
        raise ValueError("HRO source code changed after the registered run")
    for seed in SEEDS:
        path = inputs["model_paths"][str(seed)]
        if protocol["checkpoint_sha256"][str(seed)] != sha(path):
            raise ValueError(f"Checkpoint changed for seed {seed}")
    if result["fresh_training_calls"] != 0 or result["fresh_solver_calls"] != 0:
        raise ValueError("Audit records a training or solver call")
    if result["persistent_replay_max_abs_state"] > 1e-8 or result["persistent_replay_max_abs_field"] > 1e-8:
        raise ValueError("Persistent custom replay is not exact")
    if len(result["gradient_rows"]) != len(SEEDS):
        raise ValueError("Gradient row count changed")
    if len(result["rollout_rows"]) != len(SEEDS) * 2 * len(RESET_MODES):
        raise ValueError("Rollout row count changed")
    replay_gradients = []
    replay_rollouts = []
    replay_exactness = []
    times = torch.linspace(0.0, 1.0, TIME_COUNT, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, POSITION_COUNT, dtype=torch.float64)
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for seed in SEEDS:
            model_path = inputs["model_paths"][str(seed)]
            model = HierarchicalStateOperator.load(model_path)
            gradient = _objective_gradients(
                model,
                inputs["data"],
                inputs["fixed"],
                inputs["state_rows"],
                inputs["field_rows"],
            )
            gradient.update({"seed": int(seed), "checkpoint_sha256": sha(model_path)})
            replay_gradients.append(gradient)
            model.eval()
            for case_offset, case_index in enumerate(inputs["fixed"]):
                case_id = str(inputs["data"]["case_ids"][case_index])
                persistent = None
                for mode in RESET_MODES:
                    replay = _rollout_case(
                        model,
                        inputs["data"]["initial"][case_index],
                        inputs["data"]["control"][case_index],
                        case_id,
                        mode,
                        times,
                        positions,
                    )
                    if mode == "persistent":
                        persistent = replay
                    replay_rollouts.append(
                        {
                            "seed": int(seed),
                            "case_id": case_id,
                            "material": _material(case_id),
                            "mode": mode,
                            "metrics": _metrics(
                                replay["state"],
                                replay["field"],
                                inputs["data"],
                                int(inputs["state_rows"][case_offset]),
                                int(inputs["field_rows"][case_offset]),
                            ),
                            "memory_l2": replay["memory_l2"],
                        }
                    )
                if persistent is None:
                    raise ValueError("Persistent replay was not produced")
                material_features = _material_features([case_id], model)
                with torch.no_grad():
                    prediction = model(
                        torch.from_numpy(inputs["data"]["initial"][case_index : case_index + 1]),
                        torch.from_numpy(inputs["data"]["control"][case_index : case_index + 1]),
                        3,
                        times=times,
                        positions=positions,
                        material_features=material_features,
                    )
                forward_state = prediction["states"][0, prediction["keys"].index((3, 4))].numpy()
                forward_field = prediction["fields"][0, prediction["field_keys"].index((3, 4))].numpy()
                replay_exactness.append(
                    {
                        "seed": int(seed),
                        "case_id": case_id,
                        "state_max_abs": float(np.max(np.abs(persistent["state"] - forward_state))),
                        "field_max_abs": float(np.max(np.abs(persistent["field"] - forward_field))),
                    }
                )
    replay_summary = _aggregate_rollouts(replay_rollouts)
    _same_value(replay_gradients, result["gradient_rows"], "gradient_rows")
    _same_value(replay_rollouts, result["rollout_rows"], "rollout_rows")
    _same_value(replay_summary, result["rollout_aggregate"], "rollout_aggregate")
    _same_value(replay_exactness, result["persistent_replay_exactness"], "persistent_replay_exactness")
    replay_state_max = max(item["state_max_abs"] for item in replay_exactness)
    replay_field_max = max(item["field_max_abs"] for item in replay_exactness)
    if replay_state_max > 1e-8 or replay_field_max > 1e-8:
        raise ValueError("Recomputed persistent rollout is not exact")
    return {
        "status": "verified_hro_c3s4_transition_memory_audit",
        "checkpoint_count": len(SEEDS),
        "rollout_count": len(result["rollout_rows"]),
        "persistent_replay_exact": replay_state_max == 0.0 and replay_field_max == 0.0,
        "gradient_rows_replayed": len(replay_gradients),
        "all_controlled_rollouts_replayed": len(replay_rollouts),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    response = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(response, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

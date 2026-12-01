"""Screen shared and Parameter 1/2 HTF time-gated readout heads.

The state transition and shared HRO backbone are frozen. A zero-initialized
time-gated fluid residual head is fitted either jointly across the two current
parameter groups or separately for each group. Validation composes the HTF
stage-4 output with the already audited joint SMA readout, preserving the SMA
channel and all non-stage-4 outputs exactly. The historical held-out cases are
excluded because a previous audit already opened that split.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import hro_htf_stage4_frozen_adapter_screen as adapter_reference
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig


EXPERIMENT = "hro_parameter_time_gate_head_bank_20261130_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT
BASELINE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010"
SMA_ROOT = ROOT / "evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3"
SEEDS = (20261121, 20261122, 20261123)
UPDATES = 120
LEARNING_RATE = 3e-4
RESIDUAL_SCALE = 0.25
INVARIANCE_TOLERANCE = 1e-12
TIME_INDICES = np.asarray([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49], dtype=int)
POSITION_INDICES = np.linspace(0, 100, 51, dtype=int)
GROUPS = ("Parameter 1", "Parameter 2")
BRANCHES = {
    "shared_time_gated": None,
    "parameter_1_time_gated": "Parameter 1",
    "parameter_2_time_gated": "Parameter 2",
}
STAGE4_FIELD_INDICES = (1, 3)  # c1s4 and c2s4 in a two-cycle HRO prediction


def _parameter_label(case_id: str) -> str:
    return "Parameter 2" if "_recas_" in case_id.lower() else "Parameter 1"


def _group_ids(ids: list[str], label: str) -> list[str]:
    return [case_id for case_id in ids if _parameter_label(case_id) == label]


def _source_path(seed: int) -> Path:
    path = BASELINE_ROOT / f"s{seed}/model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen HRO source checkpoint: {path}")
    return path


def _sma_path(seed: int) -> Path:
    path = SMA_ROOT / f"s{seed}/model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing joint SMA checkpoint: {path}")
    return path


def _assert_checkpoint_compatibility(seed: int) -> dict[str, int]:
    base_payload = torch.load(_source_path(seed), map_location="cpu", weights_only=True)
    sma_payload = torch.load(_sma_path(seed), map_location="cpu", weights_only=True)
    base_weights = base_payload["weights"]
    sma_weights = sma_payload["weights"]
    common = sorted(set(base_weights) & set(sma_weights))
    changed = [key for key in common if not torch.equal(base_weights[key], sma_weights[key])]
    added = sorted(set(sma_weights) - set(base_weights))
    expected_added_prefix = "decoder.material_solid_stage_expert_residual_outputs."
    if changed or not added or any(not key.startswith(expected_added_prefix) for key in added):
        raise ValueError(f"Joint SMA checkpoint is not an additive readout: changed={changed[:8]}, added={added[:8]}")
    return {"common_tensors": len(common), "added_sma_head_tensors": len(added)}


def _material_features(ids: list[str]) -> torch.Tensor:
    return torch.tensor(
        [[1.0, 0.0] if _parameter_label(case_id) == "Parameter 1" else [0.0, 1.0]
         for case_id in ids],
        dtype=torch.float64,
    )


def _transfer_with_time_gate(source_path: Path, seed: int) -> tuple[HierarchicalStateOperator, list[str]]:
    payload = torch.load(source_path, map_location="cpu", weights_only=True)
    config_values = dict(payload["config"])
    if any(config_values.get(key) for key in (
        "decoder_channel_heads", "decoder_fluid_head", "decoder_fluid_residual_head",
        "decoder_fluid_stage_heads", "decoder_fluid_stage_residual_head",
        "decoder_material_fluid_stage_residual_head",
        "decoder_material_fluid_stage_expert_residual_head",
        "decoder_material_solid_stage_expert_residual_head",
        "decoder_fluid_time_residual_head",
    )):
        raise ValueError("The chosen source checkpoint must have an unadapted shared decoder")
    config_values["decoder_fluid_time_residual_head"] = True
    config_values["decoder_fluid_residual_scale"] = RESIDUAL_SCALE
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + 931000)
        model = HierarchicalStateOperator(
            adapter_reference._base_from_payload(payload), OperatorConfig(**config_values),
        )
    missing, unexpected = model.load_state_dict(payload["weights"], strict=False)
    expected_missing = sorted(
        key for key in model.state_dict()
        if key.startswith("decoder.fluid_time_residual_output.") and key not in payload["weights"]
    )
    if sorted(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected time-gate transfer mismatch: missing={missing}, unexpected={unexpected}")
    trainable_names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("decoder.fluid_time_residual_output.")
        if parameter.requires_grad:
            trainable_names.append(name)
    if not trainable_names:
        raise ValueError("The time-gated HTF readout has no trainable parameters")
    model.eval()
    return model, trainable_names


def _predict(model: HierarchicalStateOperator, arrays: dict, ids: list[str], *, material: bool) -> dict[str, np.ndarray]:
    model.eval()
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    with torch.no_grad():
        result = model(
            arrays["initial"], arrays["control"], 2,
            times=times, positions=positions,
            material_features=_material_features(ids) if material else None,
        )
    arrays_out = {key: result[key].cpu().numpy() for key in ("states", "fields")}
    if not all(np.isfinite(value).all() for value in arrays_out.values()):
        raise ValueError("Non-finite time-gated readout output")
    return arrays_out


def _state_and_sma_invariance(source_prediction: dict, joint_prediction: dict) -> dict[str, float]:
    return {
        "state_max_abs": float(np.max(np.abs(source_prediction["states"] - joint_prediction["states"]))),
        "sma_max_abs": float(np.max(np.abs(source_prediction["fields"][:, :, 0] - joint_prediction["fields"][:, :, 0]))),
        "htf_max_abs": float(np.max(np.abs(source_prediction["fields"][:, :, 1] - joint_prediction["fields"][:, :, 1]))),
    }


def _loss(model: HierarchicalStateOperator, arrays: dict, ids: list[str]) -> torch.Tensor:
    times = torch.as_tensor(TIME_INDICES / 49.0, dtype=torch.float64)
    positions = torch.as_tensor(POSITION_INDICES / 100.0, dtype=torch.float64)
    prediction = model(arrays["initial"], arrays["control"], 2, times=times, positions=positions)
    target = arrays["fields"][:, 3, 1][:, TIME_INDICES][:, :, POSITION_INDICES]
    error = (prediction["fields"][:, 3, 1] - target) / model.decoder.field_scale[1]
    normalized_time = TIME_INDICES / 49.0
    normalized_position = POSITION_INDICES / 100.0
    late = torch.as_tensor(normalized_time >= 0.60)
    mid = torch.as_tensor((normalized_time > 0.20) & (normalized_time < 0.60))
    early_outer = torch.as_tensor((normalized_time > 0.0) & (normalized_time <= 0.20))[:, None] & torch.as_tensor(normalized_position >= 0.80)[None, :]
    late_loss = error[:, late, :].square().mean()
    mid_loss = error[:, mid, :].square().mean()
    protected_early = error.square().masked_select(early_outer[None, :, :].expand_as(error)).mean()
    return late_loss + 0.5 * mid_loss + 0.75 * protected_early


def _train_branch(destination: Path, source_path: Path, seed: int, arrays: dict,
                  all_ids: list[str], fit_ids: list[str], data_hashes: dict) -> dict:
    destination.mkdir(parents=True)
    fit_arrays = _case_subset(arrays, all_ids, fit_ids)
    model, trainable_names = _transfer_with_time_gate(source_path, seed)
    source_model = HierarchicalStateOperator.load(source_path)
    source_prediction = _predict(source_model, fit_arrays, fit_ids, material=False)
    initial_prediction = _predict(model, fit_arrays, fit_ids, material=False)
    if (np.max(np.abs(source_prediction["states"] - initial_prediction["states"])) > INVARIANCE_TOLERANCE or
            np.max(np.abs(source_prediction["fields"] - initial_prediction["fields"])) > INVARIANCE_TOLERANCE):
        raise ValueError("Zero-initialized residual head failed exact source replay")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=1e-4)
    history = []
    started = time.perf_counter()
    for update in range(UPDATES):
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(model, fit_arrays, fit_ids)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"update": update + 1, "loss": float(loss.detach()),
                        "gradient_norm_before_clip": float(norm), "fit_case_count": len(fit_ids)})
    elapsed = float(time.perf_counter() - started)
    model.save(destination / "model.pt", metadata={
        "status": "internal_parameter_conditioned_time_gate_screen",
        "seed": int(seed), "updates": UPDATES, "fit_parameter_label": _parameter_label(fit_ids[0]) if len({_parameter_label(x) for x in fit_ids}) == 1 else "Shared",
        "data_sha256": data_hashes, "fresh_solver_calls": 0,
    })
    with (destination / "training_state.pt").open("xb") as handle:
        torch.save({"optimizer": optimizer.state_dict(), "completed_updates": UPDATES}, handle)
    write(destination / "history.json", history)
    return {"seed": int(seed), "fit_case_count": len(fit_ids), "trainable_parameters": trainable_names,
            "updates": UPDATES, "training_seconds": elapsed, "final_loss": history[-1]["loss"],
            "model_sha256": sha(destination / "model.pt")}


def _compose_validation(joint_path: Path, adapter_paths: dict[str, Path], arrays: dict,
                        ids: list[str]) -> tuple[dict, dict]:
    joint_prediction = _predict(HierarchicalStateOperator.load(joint_path), arrays, ids, material=True)
    composite = {key: value.copy() for key, value in joint_prediction.items()}
    branch_predictions = {}
    for label in GROUPS:
        model = HierarchicalStateOperator.load(adapter_paths[label])
        branch_predictions[label] = _predict(model, arrays, ids, material=False)
        state_delta = np.max(np.abs(branch_predictions[label]["states"] - joint_prediction["states"]))
        if state_delta > INVARIANCE_TOLERANCE:
            raise ValueError(f"Adapter {label} changed state dynamics: {state_delta}")
    for sample, case_id in enumerate(ids):
        label = _parameter_label(case_id)
        composite["fields"][sample, STAGE4_FIELD_INDICES, 1] = branch_predictions[label]["fields"][sample, STAGE4_FIELD_INDICES, 1]
    return joint_prediction, composite


def _window_metrics(prediction: dict, arrays: dict, ids: list[str]) -> dict:
    truth = arrays["fields"].numpy()
    fields = prediction["fields"]
    times = np.linspace(0.0, 1.0, truth.shape[3])
    positions = np.linspace(0.0, 1.0, truth.shape[4])
    windows = {
        "entry_htf_K": (times == 0.0, np.ones_like(positions, dtype=bool)),
        "early_outer_htf_K": ((times >= 1.0 / 49.0) & (times <= 0.20), positions >= 0.80),
        "mid_htf_K": ((times > 0.20) & (times <= 0.60), np.ones_like(positions, dtype=bool)),
        "late_htf_K": (times >= 0.60, np.ones_like(positions, dtype=bool)),
    }
    result = {label: {} for label in GROUPS}
    for label in GROUPS:
        use = np.asarray([_parameter_label(case_id) == label for case_id in ids])
        if not use.any():
            raise ValueError(f"Validation split has no {label} case")
        for metric, (time_mask, radial_mask) in windows.items():
            stage_errors = []
            for stage_index in STAGE4_FIELD_INDICES:
                error = fields[use, stage_index, 1][:, time_mask][:, :, radial_mask] - truth[use, stage_index, 1][:, time_mask][:, :, radial_mask]
                stage_errors.append(error.reshape(-1))
            values = np.concatenate(stage_errors)
            result[label][metric] = float(np.sqrt(np.mean(np.square(values))))
        for stage_index, name in zip(STAGE4_FIELD_INDICES, ("c1s4_htf_rmse_K", "c2s4_htf_rmse_K")):
            error = fields[use, stage_index, 1] - truth[use, stage_index, 1]
            result[label][name] = float(np.sqrt(np.mean(np.square(error))))
    return result


def _compare(reference: dict, candidate: dict) -> dict:
    ref_values = _window_metrics(reference, _VALIDATION_ARRAYS, _VALIDATION_IDS)
    cand_values = _window_metrics(candidate, _VALIDATION_ARRAYS, _VALIDATION_IDS)
    ratios = {}
    for label in GROUPS:
        ratios[label] = {
            key: (cand_values[label][key] / ref_values[label][key] - 1.0)
            for key in ref_values[label]
        }
    invariance = {
        "states_max_abs": float(np.max(np.abs(reference["states"] - candidate["states"]))),
        "sma_max_abs": float(np.max(np.abs(reference["fields"][:, :, 0] - candidate["fields"][:, :, 0]))),
        "stage2_htf_max_abs": float(np.max(np.abs(reference["fields"][:, [0, 2], 1] - candidate["fields"][:, [0, 2], 1]))),
        "stage4_entry_htf_max_abs": float(np.max(np.abs(reference["fields"][:, list(STAGE4_FIELD_INDICES), 1, 0] - candidate["fields"][:, list(STAGE4_FIELD_INDICES), 1, 0]))),
    }
    return {"reference": ref_values, "candidate": cand_values, "relative_change": ratios,
            "invariance": invariance}


def _records_close(left, right, tolerance: float = 1e-12) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_records_close(left[key], right[key], tolerance) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_records_close(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(left, right, rtol=tolerance, atol=tolerance))
    return left == right


def preflight(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a fresh output directory before starting the screen")
    arrays, all_ids, _ = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Expected HRO fixed fitting/validation split has changed")
    validation_arrays = _case_subset(arrays, all_ids, list(VALIDATION_CASE_IDS))
    per_seed = {}
    for seed in SEEDS:
        compatibility = _assert_checkpoint_compatibility(seed)
        source = _predict(HierarchicalStateOperator.load(_source_path(seed)), validation_arrays,
                          list(VALIDATION_CASE_IDS), material=False)
        joint = _predict(HierarchicalStateOperator.load(_sma_path(seed)), validation_arrays,
                         list(VALIDATION_CASE_IDS), material=True)
        if (np.max(np.abs(source["states"] - joint["states"])) > INVARIANCE_TOLERANCE or
                np.max(np.abs(source["fields"][:, :, 1] - joint["fields"][:, :, 1])) > INVARIANCE_TOLERANCE):
            raise ValueError(f"Joint SMA checkpoint changed state or HTF outputs for seed {seed}")
        adapter, trainable = _transfer_with_time_gate(_source_path(seed), seed)
        zero = _predict(adapter, validation_arrays, list(VALIDATION_CASE_IDS), material=False)
        if (np.max(np.abs(source["states"] - zero["states"])) > INVARIANCE_TOLERANCE or
                np.max(np.abs(source["fields"] - zero["fields"])) > INVARIANCE_TOLERANCE):
            raise ValueError(f"Zero-initialized HTF adapter changed its source for seed {seed}")
        per_seed[str(seed)] = {
            "checkpoint_compatibility": compatibility,
            "joint_sma_state_max_abs": float(np.max(np.abs(source["states"] - joint["states"]))),
            "joint_sma_htf_max_abs": float(np.max(np.abs(source["fields"][:, :, 1] - joint["fields"][:, :, 1]))),
            "zero_init_state_max_abs": float(np.max(np.abs(source["states"] - zero["states"]))),
            "zero_init_field_max_abs": float(np.max(np.abs(source["fields"] - zero["fields"]))),
            "trainable_parameters": trainable,
        }
    counts = {label: {"fit": len(_group_ids(list(FIT_CASE_IDS), label)),
                      "validation": len(_group_ids(list(VALIDATION_CASE_IDS), label))}
              for label in GROUPS}
    return {"status": "passed_parameter_time_gate_head_bank_preflight",
            "per_seed": per_seed, "case_counts": counts,
            "fresh_training_calls": 0, "fresh_solver_calls": 0,
            "test_cases_read": False, "output_exists": output.exists()}


def _gate(comparison: dict) -> dict:
    per_parameter = comparison["relative_change"]
    invariance = comparison["invariance"]
    exact_fields = ("states_max_abs", "sma_max_abs", "stage2_htf_max_abs", "stage4_entry_htf_max_abs")
    protected = all(invariance[key] <= INVARIANCE_TOLERANCE for key in exact_fields)
    group_gates = {}
    for label in per_parameter:
        changes = per_parameter[label]
        group_gates[label] = {
            "late_htf_improved": changes["late_htf_K"] < 0.0 and comparison["late_improvement_seed_count"][label] >= 2,
            "early_outer_regression_within_5pct": changes["early_outer_htf_K"] <= 0.05,
            "mid_htf_regression_within_5pct": changes["mid_htf_K"] <= 0.05,
            "c1s4_regression_within_5pct": changes["c1s4_htf_rmse_K"] <= 0.05,
            "c2s4_regression_within_5pct": changes["c2s4_htf_rmse_K"] <= 0.05,
        }
    passed = protected and all(all(values.values()) for values in group_gates.values())
    return {"protected_outputs_exact": protected, "by_parameter": group_gates,
            "screen_passed": passed, "candidate_promoted": False,
            "promotion_note": "Internal validation only; the previously opened historical test split is excluded and independent transfer remains unverified."}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    global _VALIDATION_ARRAYS, _VALIDATION_IDS
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory for this time-gated readout screen")
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Expected HRO fixed fitting/validation split has changed")
    for label in GROUPS:
        if not _group_ids(FIT_CASE_IDS, label) or len(_group_ids(VALIDATION_CASE_IDS, label)) != 1:
            raise ValueError(f"Unexpected {label} case count in the fixed split")
    checkpoint_compatibility = {str(seed): _assert_checkpoint_compatibility(seed) for seed in SEEDS}
    output.mkdir(parents=True)
    _VALIDATION_IDS = list(VALIDATION_CASE_IDS)
    _VALIDATION_ARRAYS = _case_subset(arrays, all_ids, _VALIDATION_IDS)
    protocol = {
        "status": "written_before_parameter_time_gate_head_bank_screen",
        "experiment": EXPERIMENT,
        "public_parameter_labels": list(GROUPS),
        "group_definition": "Parameter 1 and Parameter 2 are dataset condition groups, not individual scalar parameters.",
        "existing_data_only": True,
        "source_roots": {
            "frozen_backbone": BASELINE_ROOT.relative_to(ROOT).as_posix(),
            "joint_sma_readout": SMA_ROOT.relative_to(ROOT).as_posix(),
        },
        "source_checkpoint_sha256": {
            "frozen_backbone": {str(seed): sha(_source_path(seed)) for seed in SEEDS},
            "joint_sma_readout": {str(seed): sha(_sma_path(seed)) for seed in SEEDS},
        },
        "checkpoint_compatibility": checkpoint_compatibility,
        "seeds": list(SEEDS), "updates_per_branch": UPDATES, "learning_rate": LEARNING_RATE,
        "fit_case_ids_by_parameter": {label: _group_ids(list(FIT_CASE_IDS), label) for label in GROUPS},
        "validation_case_ids_by_parameter": {label: _group_ids(list(VALIDATION_CASE_IDS), label) for label in GROUPS},
        "branches": {key: (value if value is not None else "both parameter groups") for key, value in BRANCHES.items()},
        "adapter": {
            "architecture": "zero-initialized time-gated HTF residual decoder head",
            "core_time_gate": "normalized_time squared; exact zero correction at field entry",
            "residual_scale": RESIDUAL_SCALE,
            "trainable_scope": "decoder.fluid_time_residual_output only",
            "frozen_scope": "state transition, recurrent memory, encoders, attention, and shared decoder",
            "training_target": "cycle-2 stage-4 HTF field",
            "loss": "late-time HTF MSE + 0.5 mid-time MSE + 0.75 early outer-radius MSE",
            "validation_composition": "route HTF stage-4 outputs by Parameter label and preserve the audited joint SMA channel; all stage-2 HTF outputs remain from the reference",
        },
        "data_sha256": hashes,
        "fresh_solver_calls": 0,
        "fresh_training_branches": len(BRANCHES) * len(SEEDS),
        "historical_test_split": "Previously opened by an earlier three-cycle audit; no test files or scores are read in this screen.",
        "test_cases_read": False,
        "candidate_promoted": False,
        "source_code_sha256": {
            "examples/hro_parameter_time_gate_head_bank.py": sha(Path(__file__).resolve()),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    write(output / "protocol.json", protocol)
    branch_summaries = {}
    training_started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for branch_name, label in BRANCHES.items():
            branch_summaries[branch_name] = {}
            for seed in SEEDS:
                fit_ids = list(FIT_CASE_IDS) if label is None else _group_ids(list(FIT_CASE_IDS), label)
                destination = output / branch_name / f"s{seed}"
                branch_summaries[branch_name][str(seed)] = _train_branch(
                    destination, _source_path(seed), seed, arrays, all_ids, fit_ids, hashes,
                )
    training_seconds = float(time.perf_counter() - training_started)
    candidate_rows = {}
    gates = {}
    for branch_name, label in BRANCHES.items():
        candidate_rows[branch_name] = []
        for seed in SEEDS:
            source_path = _source_path(seed)
            joint_path = _sma_path(seed)
            adapter_path = output / branch_name / f"s{seed}/model.pt"
            adapter_map = {group: adapter_path for group in GROUPS}
            reference, candidate = _compose_validation(
                joint_path, adapter_map, _VALIDATION_ARRAYS, _VALIDATION_IDS,
            )
            if label is not None:
                # Only the declared Parameter group uses this branch. Keep the
                # other group's reference HTF output unchanged in this route.
                prediction = _predict(HierarchicalStateOperator.load(adapter_path), _VALIDATION_ARRAYS,
                                     _VALIDATION_IDS, material=False)
                candidate = {key: value.copy() for key, value in reference.items()}
                rows = [i for i, case_id in enumerate(_VALIDATION_IDS) if _parameter_label(case_id) == label]
                candidate["fields"][rows, STAGE4_FIELD_INDICES, 1] = prediction["fields"][rows, STAGE4_FIELD_INDICES, 1]
            comparison = _compare(reference, candidate)
            candidate_rows[branch_name].append({"seed": seed, "metrics": comparison["candidate"],
                                                "relative_change": comparison["relative_change"],
                                                "invariance": comparison["invariance"]})
            path = output / branch_name / f"s{seed}/validation.json"
            write(path, {"reference": comparison["reference"], "candidate": comparison["candidate"],
                         "relative_change": comparison["relative_change"],
                         "invariance": comparison["invariance"]})
        # The group-specific branches combine into a single parameter-routed
        # candidate, evaluated with both labels on the same fixed split.
        if branch_name == "shared_time_gated":
            gates[branch_name] = _gate(_aggregate_comparisons(candidate_rows[branch_name]))
        elif label is not None:
            gates[branch_name] = _gate(_aggregate_comparisons(candidate_rows[branch_name], only_parameter=label))

    routed_rows = []
    for seed in SEEDS:
        reference, candidate = _compose_validation(
            _sma_path(seed),
            {label: output / branch_name / f"s{seed}/model.pt"
             for branch_name, label in (("parameter_1_time_gated", "Parameter 1"),
                                        ("parameter_2_time_gated", "Parameter 2"))},
            _VALIDATION_ARRAYS, _VALIDATION_IDS,
        )
        comparison = _compare(reference, candidate)
        routed_rows.append({"seed": seed, "reference": comparison["reference"],
                            "candidate": comparison["candidate"],
                            "relative_change": comparison["relative_change"],
                            "invariance": comparison["invariance"]})
        route_validation = output / "parameter_routed_candidate" / f"s{seed}/validation.json"
        route_validation.parent.mkdir(parents=True, exist_ok=True)
        write(route_validation, routed_rows[-1])
    gates["parameter_routed_candidate"] = _gate(_aggregate_comparisons(routed_rows))
    summary = {
        "status": "completed_parameter_time_gate_head_bank_screen",
        "fresh_training_calls": len(BRANCHES) * len(SEEDS), "fresh_solver_calls": 0,
        "test_cases_read": False, "candidate_promoted": False,
        "training_seconds": training_seconds,
        "branch_training": branch_summaries,
        "per_seed_parameter_routed": routed_rows,
        "gates": gates,
        "artifacts": {},
    }
    summary["artifacts"] = {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "summary.json"
    }
    write(output / "summary.json", summary)
    return {"status": summary["status"], "selected_candidate": gates["parameter_routed_candidate"]["screen_passed"],
            "training_seconds": training_seconds, "fresh_training_calls": summary["fresh_training_calls"],
            "fresh_solver_calls": 0, "test_cases_read": False}


def _aggregate_comparisons(rows: list[dict], only_parameter: str | None = None) -> dict:
    selected = GROUPS if only_parameter is None else (only_parameter,)
    result = {"relative_change": {label: {} for label in selected},
              "late_improvement_seed_count": {}, "invariance": {}}
    metric_keys = set.intersection(*(set(row["relative_change"][label]) for row in rows for label in selected))
    for label in selected:
        result["late_improvement_seed_count"][label] = sum(
            row["relative_change"][label]["late_htf_K"] < 0.0 for row in rows
        )
        for key in metric_keys:
            values = [row["relative_change"][label][key] for row in rows]
            result["relative_change"][label][key] = float(np.mean(values))
    for key in rows[0]["invariance"]:
        result["invariance"][key] = max(row["invariance"][key] for row in rows)
    return result


_VALIDATION_ARRAYS: dict | None = None
_VALIDATION_IDS: list[str] = []


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    global _VALIDATION_ARRAYS, _VALIDATION_IDS
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot checksum changed")
    if protocol["test_cases_read"] or summary["test_cases_read"]:
        raise ValueError("This screen must not read historical test cases")
    checkpoint_compatibility = {str(seed): _assert_checkpoint_compatibility(seed) for seed in SEEDS}
    if checkpoint_compatibility != protocol["checkpoint_compatibility"]:
        raise ValueError("Source and joint-SMA checkpoints no longer match")
    _VALIDATION_IDS = list(VALIDATION_CASE_IDS)
    _VALIDATION_ARRAYS = _case_subset(arrays, all_ids, _VALIDATION_IDS)
    for seed in SEEDS:
        for branch_name in BRANCHES:
            model_path = output / branch_name / f"s{seed}/model.pt"
            model = HierarchicalStateOperator.load(model_path)
            # Exact replay against the recorded internal validation prediction.
            saved = json.loads((output / branch_name / f"s{seed}/validation.json").read_text(encoding="utf-8"))
            reference, candidate = _compose_validation(
                _sma_path(seed), {label: model_path for label in GROUPS},
                _VALIDATION_ARRAYS, _VALIDATION_IDS,
            )
            branch_label = BRANCHES[branch_name]
            if branch_label is not None:
                routed = _predict(model, _VALIDATION_ARRAYS, _VALIDATION_IDS, material=False)
                candidate = {key: value.copy() for key, value in reference.items()}
                rows = [i for i, case_id in enumerate(_VALIDATION_IDS) if _parameter_label(case_id) == branch_label]
                candidate["fields"][rows, STAGE4_FIELD_INDICES, 1] = routed["fields"][rows, STAGE4_FIELD_INDICES, 1]
            replay = _compare(reference, candidate)
            current = {"reference": replay["reference"], "candidate": replay["candidate"],
                       "relative_change": replay["relative_change"], "invariance": replay["invariance"]}
            if not _records_close(saved, current):
                raise ValueError(f"Validation replay mismatch: {branch_name}/s{seed}")
    routed_rows = []
    for seed in SEEDS:
        paths = {label: output / branch_name / f"s{seed}/model.pt"
                 for branch_name, label in (("parameter_1_time_gated", "Parameter 1"),
                                            ("parameter_2_time_gated", "Parameter 2"))}
        reference, candidate = _compose_validation(_sma_path(seed), paths, _VALIDATION_ARRAYS, _VALIDATION_IDS)
        comparison = _compare(reference, candidate)
        routed_rows.append({"seed": seed, "reference": comparison["reference"],
                            "candidate": comparison["candidate"],
                            "relative_change": comparison["relative_change"],
                            "invariance": comparison["invariance"]})
    if not _records_close(routed_rows, summary["per_seed_parameter_routed"]):
        raise ValueError("Parameter-routed candidate replay mismatch")
    if summary["candidate_promoted"] or summary["fresh_solver_calls"] != 0:
        raise ValueError("Screen must not promote a candidate or call a solver")
    return {"status": "verified_parameter_time_gate_head_bank_screen",
            "checkpoint_replays": len(BRANCHES) * len(SEEDS),
            "routed_validation_replays": len(SEEDS), "fresh_solver_calls": 0,
            "test_cases_read": False, "candidate_promoted": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only and args.preflight_only:
        parser.error("Choose at most one of --verify-only and --preflight-only")
    result = verify(args.output) if args.verify_only else preflight(args.output) if args.preflight_only else run(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

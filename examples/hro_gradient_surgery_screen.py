"""Screen gradient surgery for the recAS late-time SMA objective.

This study is deliberately a continuation study, not a fresh training run.
Each branch starts from the same saved protected-state control checkpoint and
the same AdamW state, then appends a fixed 120 updates at ``3e-5``.  The
ordinary continuation is compared with three projection strengths.  Only the
existing six fitting cases and two internal validation cases are used; sealed
test cases and the physical solver remain untouched.
"""

import argparse
import copy
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .hro_internal_validation import (
    FIT_CASE_IDS,
    VALIDATION_CASE_IDS,
    _aggregate,
    _case_subset,
    _predict,
    _rmse,
    _score,
)
from .hro_spatial_ablation import _query_positions, _resolve_loss_settings
from .hro_temporal_profile_ablation import _temporal_score
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v12.learning_coordinate_operator import interpolate
from SciML.models.v13.gradient_surgery import (
    project_auxiliary_against_protected_gradients,
    project_conflicting_auxiliary_gradient,
)
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, joint_loss


SOURCE_RUN = ROOT / "evidence/experiments/hro_temporal_material_time_gate_screen_20261127_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_gradient_surgery_screen_20261127_r1"
SEEDS = (20261121, 20261122, 20261123)
UPDATES = 120
BATCH_CASES = 2
CONTINUATION_LR = 3e-5
LATE_START = 0.5

# The control settings are copied from the completed protected-state screen at
# runtime and recorded in protocol.json.  The values below are only a guard
# used by tests and by the protocol validator.
EXPECTED_CONTROL_KEYS = (
    "spatial_points",
    "gradient_weight",
    "curvature_weight",
    "field_channel_weights",
    "spatial_jitter_fraction",
    "entry_time_weight",
    "entry_field_weight",
    "state_block_weights",
    "state_stage_weights",
)
CANDIDATES = {
    "continuation_control": 0.0,
    "gradient_projection_005": 0.05,
    "gradient_projection_010": 0.10,
    "gradient_projection_020": 0.20,
}
TRAIN_FIELD_KEYS = ("c1s2", "c1s4", "c2s2", "c2s4")


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _load_source_protocol() -> dict:
    path = SOURCE_RUN / "protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    control = protocol.get("candidates", {}).get("protected_state_control")
    if not isinstance(control, dict):
        raise ValueError("Source run has no protected_state_control candidate")
    missing = [key for key in EXPECTED_CONTROL_KEYS if key not in control]
    if missing:
        raise ValueError(f"Source control settings are incomplete: {missing}")
    if tuple(protocol.get("seeds", ())) != SEEDS:
        raise ValueError("Source run seed set changed")
    if int(protocol.get("updates_per_seed", -1)) != UPDATES:
        raise ValueError("Source run update count changed")
    return protocol


def _source_paths(seed: int) -> tuple[Path, Path]:
    branch = SOURCE_RUN / "protected_state_control" / f"s{seed}"
    return branch / "model.pt", branch / "training_state.pt"


def _saved_rng(training_state_path: Path) -> tuple[np.random.Generator, dict]:
    state = torch.load(training_state_path, map_location="cpu", weights_only=False)
    if int(state.get("completed_updates", -1)) != UPDATES:
        raise ValueError(f"Unexpected source update count in {training_state_path}")
    torch_rng = state.get("torch_rng")
    if not isinstance(torch_rng, torch.Tensor):
        raise ValueError("Source training state has no torch RNG state")
    torch.set_rng_state(torch_rng.clone())
    rng = np.random.default_rng()
    rng.bit_generator.state = json.loads(state["numpy_rng_json"])
    return rng, state


def _late_field_combo_loss(prediction, field_truth, model, times, case_ids, objectives,
                           positions=None):
    """Weighted time-, material-, and position-conditional field error.

    Objectives default to recAS and have no upper time or position bound.
    """
    total = prediction["fields"].sum() * 0.0
    for objective in objectives:
        channel = int(objective["channel"])
        start_fraction = float(objective.get("start_fraction", LATE_START))
        end_fraction = float(objective.get("end_fraction", 1.0))
        weight = float(objective.get("weight", 1.0))
        material = str(objective.get("material", "recAS"))
        if channel not in (0, 1):
            raise ValueError("Auxiliary field channel must be 0 (SMA) or 1 (HTF)")
        if start_fraction < 0.0 or end_fraction > 1.0 or start_fraction > end_fraction:
            raise ValueError("Auxiliary field time interval must be ordered within [0, 1]")
        if weight < 0.0:
            raise ValueError("Auxiliary field objective weight must be non-negative")
        if material not in ("recA", "recAS", "all"):
            raise ValueError("Auxiliary field material must be recA, recAS, or all")
        use = torch.tensor(
            [material == "all" or _material(case_id) == material for case_id in case_ids],
            dtype=torch.bool,
            device=prediction["fields"].device,
        )
        position_window = objective.get("position_window")
        if position_window is None:
            radial = slice(None)
        else:
            if positions is None:
                raise ValueError("Position-window objectives require query positions")
            if len(position_window) != 2:
                raise ValueError("position_window must contain lower and upper bounds")
            lower, upper = (float(value) for value in position_window)
            if lower < 0.0 or upper > 1.0 or lower >= upper:
                raise ValueError("position_window must be an increasing interval in [0, 1]")
            radial = (positions >= lower) & (positions <= upper)
            if not bool(radial.any()):
                raise ValueError("position_window selects no query positions")
        field_keys = objective.get("field_keys")
        if field_keys is None:
            field_indices = slice(None)
        else:
            if (not isinstance(field_keys, (list, tuple)) or not field_keys or
                    len(set(field_keys)) != len(field_keys)):
                raise ValueError("field_keys must be a nonempty list of unique training keys")
            unknown = [key for key in field_keys if key not in TRAIN_FIELD_KEYS]
            if unknown:
                raise ValueError(f"Unknown training field keys: {unknown}")
            field_indices = [TRAIN_FIELD_KEYS.index(key) for key in field_keys]
        selected_times = (times >= start_fraction) & (times <= end_fraction)
        if not bool(use.any()) or not bool(selected_times.any()):
            continue
        predicted = prediction["fields"][use][:, :, channel][:, field_indices]
        truth = field_truth[use][:, :, channel][:, field_indices]
        predicted = predicted[:, :, selected_times, :][..., radial]
        truth = truth[:, :, selected_times, :][..., radial]
        error = (predicted - truth) / model.decoder.field_scale[channel]
        total = total + weight * error.square().mean()
    return total


def _late_field_loss(prediction, field_truth, model, times, case_ids, channel: int):
    """Normalized material-conditional field error after ``LATE_START``."""
    if channel not in (0, 1):
        raise ValueError("Auxiliary field channel must be 0 (SMA) or 1 (HTF)")
    return _late_field_combo_loss(
        prediction, field_truth, model, times, case_ids,
        ({"channel": channel, "start_fraction": LATE_START, "weight": 1.0},),
    )


def _late_sma_loss(prediction, field_truth, model, times, case_ids):
    """Backward-compatible recAS late-SMA auxiliary objective."""
    return _late_field_loss(prediction, field_truth, model, times, case_ids, 0)


def _recas_late_field_score(model, arrays, case_ids, channel: int) -> float:
    if channel not in (0, 1):
        raise ValueError("Late field score channel must be 0 (SMA) or 1 (HTF)")
    prediction = _predict(model, arrays, case_ids)
    truth = arrays["fields"].numpy()
    use = np.asarray([_material(case_id) == "recAS" for case_id in case_ids])
    if not use.any():
        raise ValueError("recAS late-SMA score requires a recAS case")
    times = np.linspace(0.0, 1.0, truth.shape[3])
    late = times >= LATE_START
    return _rmse(
        prediction["fields"][use][:, :, channel][:, :, late, :],
        truth[use][:, :, channel][:, :, late, :],
    )


def _recas_late_sma_score(model, arrays, case_ids) -> float:
    return _recas_late_field_score(model, arrays, case_ids, 0)


def _aggregate_results(rows: dict[str, list[dict]], seeds: tuple[int, ...]) -> dict:
    aggregate = _aggregate(
        {candidate: [row["base"] for row in candidate_rows]
         for candidate, candidate_rows in rows.items()},
        seeds,
    )
    for candidate, candidate_rows in rows.items():
        aggregate[candidate]["temporal"] = {}
        for key in candidate_rows[0]["temporal"]:
            values = [row["temporal"][key] for row in candidate_rows]
            aggregate[candidate]["temporal"][key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "seeds": list(seeds),
                "values": values,
            }
        values = [row["recAS_late_sma_K"] for row in candidate_rows]
        aggregate[candidate]["recAS_late_sma_K"] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "seeds": list(seeds),
            "values": values,
        }
    return aggregate


def _gate(aggregate: dict) -> dict:
    """Apply the pre-registered continuation gates against control."""
    reference = aggregate["continuation_control"]
    gates = {}
    for candidate, metrics in aggregate.items():
        state_ratios = {
            key: metrics["state"][key]["mean"] / reference["state"][key]["mean"] - 1.0
            for key in metrics["state"]
        }
        entry_safe = all(
            metrics["field"][key]["mean"] <= reference["field"][key]["mean"]
            for key in ("sma_entry_K", "htf_entry_K")
        )
        material_safe = all(
            metrics["per_material"][material]["combined_future_K"]["mean"]
            <= reference["per_material"][material]["combined_future_K"]["mean"]
            for material in ("recA", "recAS")
        )
        late_improved = (
            metrics["recAS_late_sma_K"]["mean"]
            <= reference["recAS_late_sma_K"]["mean"]
        )
        late_seed_safe = all(
            candidate_value <= reference_value
            for candidate_value, reference_value in zip(
                metrics["recAS_late_sma_K"]["values"],
                reference["recAS_late_sma_K"]["values"],
            )
        )
        gates[candidate] = {
            "state_safe": bool(max(state_ratios.values()) <= 0.05),
            "entry_safe": bool(entry_safe),
            "material_field_safe": bool(material_safe),
            "recAS_late_sma_improved_or_preserved": bool(late_improved),
            "three_seed_recAS_late_sma_non_regression": bool(late_seed_safe),
            "max_state_regression_fraction": float(max(state_ratios.values())),
            "recAS_late_sma_change_fraction": float(
                metrics["recAS_late_sma_K"]["mean"] /
                reference["recAS_late_sma_K"]["mean"] - 1.0
            ),
            "passed": bool(
                candidate != "continuation_control"
                and max(state_ratios.values()) <= 0.05
                and entry_safe
                and material_safe
                and late_improved
                and late_seed_safe
            ),
        }
    passed = [candidate for candidate, gate in gates.items() if gate["passed"]]
    selected = (
        min(passed, key=lambda name: aggregate[name]["recAS_late_sma_K"]["mean"])
        if passed else None
    )
    return {"candidates": gates, "selected_candidate": selected}


def _branch_protocol(candidate: str, strength: float, seed: int, source_model: Path,
                     source_state: Path, settings: dict, hashes: dict,
                     protect_entry: bool = False, auxiliary_channel: int = 0,
                     auxiliary_objectives=None, source_protocol_path: Path | None = None,
                     protected_auxiliary_objectives=None,
                     batch_sampling: str = "random",
                     auxiliary_parameter_modules=None) -> dict:
    if auxiliary_objectives is None:
        objective_specs = ({
            "channel": auxiliary_channel,
            "start_fraction": LATE_START,
            "weight": 1.0,
        },)
    else:
        objective_specs = tuple(auxiliary_objectives)
    protected_specs = tuple(protected_auxiliary_objectives or ())
    parameter_modules = None if auxiliary_parameter_modules is None else tuple(
        dict.fromkeys(str(module) for module in auxiliary_parameter_modules)
    )
    if parameter_modules is not None and not parameter_modules:
        raise ValueError("Auxiliary parameter module filter cannot be empty")
    if batch_sampling not in ("random", "material_stratified"):
        raise ValueError("Unknown batch sampling strategy")
    for objective in objective_specs:
        if int(objective["channel"]) not in (0, 1):
            raise ValueError("Auxiliary field channel must be 0 (SMA) or 1 (HTF)")
    for objective in protected_specs:
        if int(objective["channel"]) not in (0, 1):
            raise ValueError("Protected field channel must be 0 (SMA) or 1 (HTF)")
    source_protocol = source_protocol_path or (SOURCE_RUN / "protocol.json")
    source_summary = source_protocol.with_name("summary.json")
    protocol = {
        "status": "written_before_continuation",
        "candidate": candidate,
        "projection_strength": strength,
        "seed": seed,
        "source_checkpoint": source_model.relative_to(ROOT).as_posix(),
        "source_training_state": source_state.relative_to(ROOT).as_posix(),
        "source_checkpoint_sha256": sha(source_model),
        "source_training_state_sha256": sha(source_state),
        "appended_updates": UPDATES,
        "optimizer": "AdamW",
        "learning_rate": CONTINUATION_LR,
        "scheduler": "disabled during fixed-rate continuation",
        "batch_cases": BATCH_CASES,
        "batch_sampling": batch_sampling,
        "late_field_objective": {
            "material": "recAS",
            "field_channel": "SMA" if auxiliary_channel == 0 else "HTF",
            "decoded_stages": "cycle 1 and cycle 2 exchange fields",
            "start_fraction": LATE_START,
            "normalization": "saved decoder field scale",
        } if auxiliary_objectives is None else None,
        "late_field_objectives": [
            {
                "material": str(objective.get("material", "recAS")),
                "field_channel": "SMA" if int(objective["channel"]) == 0 else "HTF",
                "decoded_stages": list(objective.get("field_keys", TRAIN_FIELD_KEYS)),
                "start_fraction": float(objective.get("start_fraction", LATE_START)),
                "end_fraction": float(objective.get("end_fraction", 1.0)),
                "weight": float(objective.get("weight", 1.0)),
                **({"position_window": list(objective["position_window"])}
                   if "position_window" in objective else {}),
                **({"field_keys": list(objective["field_keys"])}
                   if "field_keys" in objective else {}),
                "normalization": "saved decoder field scale",
            }
            for objective in objective_specs
        ],
        "protected_objectives": (
            ["base_joint"]
            + (["entry_field"] if protect_entry else [])
            + [f"protected_field_{index}" for index in range(len(protected_specs))]
        ),
        "protected_field_objectives": [dict(objective) for objective in protected_specs],
        "auxiliary_parameter_modules": (
            list(parameter_modules) if parameter_modules is not None else None
        ),
        "auxiliary_field_channel": auxiliary_channel,
        "auxiliary_field_channels": [int(objective["channel"]) for objective in objective_specs],
        "gradient_rule": (
            "base joint gradient plus weighted auxiliary gradient after removing "
            "the component opposing every active protected gradient"
            if protect_entry or protected_specs else
            "base joint gradient plus weighted auxiliary gradient after removing "
            "the component opposing the base gradient"
        ),
        "training_case_ids": list(FIT_CASE_IDS),
        "training_cycles": [1, 2],
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "data_sha256": hashes,
        "source_code_sha256": {
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "source_run_protocol": source_protocol.relative_to(ROOT).as_posix(),
        "source_run_protocol_sha256": sha(source_protocol),
        "source_run_summary": source_summary.relative_to(ROOT).as_posix(),
        "source_run_summary_sha256": sha(source_summary),
        "note": (
            "This is a continuation from an archived checkpoint. It is not an "
            "exact reproduction of the historical source training run."
        ),
    }
    return protocol


def _mask_auxiliary_gradients(auxiliary_gradients, parameters, parameter_modules,
                              allowed_modules):
    """Keep the auxiliary update in declared parameter-name prefixes."""
    if len(auxiliary_gradients) != len(parameters) or len(parameter_modules) != len(parameters):
        raise ValueError("Auxiliary gradient and parameter metadata lengths differ")
    allowed = frozenset(str(module) for module in allowed_modules)
    matched = {
        module for module in allowed
        if any(
            name == module or name.startswith(module + ".")
            for name in parameter_modules
        )
    }
    unknown = allowed - matched
    if unknown:
        raise ValueError(
            "Unknown auxiliary parameter modules: " + ", ".join(sorted(unknown))
        )
    return tuple(
        torch.zeros_like(parameter)
        if gradient is None or not any(
            parameter_module == module or parameter_module.startswith(module + ".")
            for module in allowed
        )
        else gradient
        for parameter, parameter_module, gradient in zip(
            parameters, parameter_modules, auxiliary_gradients
        )
    )


def _run_branch(destination: Path, candidate: str, strength: float, seed: int,
                arrays: dict, ids: list[str], hashes: dict, settings: dict,
                source_model: Path, source_state: Path,
                protect_entry: bool = False, auxiliary_channel: int = 0,
                auxiliary_objectives=None, source_protocol_path: Path | None = None,
                auxiliary_history_key: str | None = None,
                protected_auxiliary_objectives=None,
                batch_sampling: str = "random",
                auxiliary_parameter_modules=None) -> dict:
    destination.mkdir(parents=True)
    write(destination / "protocol.json", _branch_protocol(
        candidate, strength, seed, source_model, source_state, settings, hashes,
        protect_entry=protect_entry, auxiliary_channel=auxiliary_channel,
        auxiliary_objectives=auxiliary_objectives,
        source_protocol_path=source_protocol_path,
        protected_auxiliary_objectives=protected_auxiliary_objectives,
        batch_sampling=batch_sampling,
        auxiliary_parameter_modules=auxiliary_parameter_modules,
    ))
    model = HierarchicalStateOperator.load(source_model)
    rng, source_training_state = _saved_rng(source_state)
    named_params = tuple(model.named_parameters())
    params = tuple(parameter for _, parameter in named_params)
    parameter_modules = tuple(name for name, _ in named_params)
    allowed_parameter_modules = None if auxiliary_parameter_modules is None else frozenset(
        str(module) for module in auxiliary_parameter_modules
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONTINUATION_LR, weight_decay=1e-4)
    optimizer.load_state_dict(source_training_state["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = CONTINUATION_LR
        group["initial_lr"] = CONTINUATION_LR
    source_grid = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    fit_arrays = _case_subset(arrays, ids, FIT_CASE_IDS)
    fit_ids = list(FIT_CASE_IDS)
    history = []
    projection_count = 0
    projection_cosines = []
    auxiliary_history_key = auxiliary_history_key or (
        "recAS_late_composite_auxiliary" if auxiliary_objectives is not None else
        ("recAS_late_sma_auxiliary" if auxiliary_channel == 0 else "recAS_late_htf_auxiliary")
    )
    started = time.perf_counter()
    model.train()
    if batch_sampling not in ("random", "material_stratified"):
        raise ValueError("Unknown batch sampling strategy")
    material_indices = {
        "recA": np.asarray([index for index, case_id in enumerate(fit_ids)
                            if _material(case_id) == "recA"], dtype=int),
        "recAS": np.asarray([index for index, case_id in enumerate(fit_ids)
                             if _material(case_id) == "recAS"], dtype=int),
    }
    if batch_sampling == "material_stratified" and BATCH_CASES != 2:
        raise ValueError("Material-stratified sampling requires a two-case batch")
    for step in range(UPDATES):
        if batch_sampling == "material_stratified":
            chosen = np.sort(np.asarray([
                rng.choice(material_indices["recA"]),
                rng.choice(material_indices["recAS"]),
            ], dtype=int))
        else:
            chosen = np.sort(rng.choice(len(fit_ids), BATCH_CASES, replace=False))
        time_indices = np.r_[0, np.sort(rng.choice(np.arange(1, 49), 6, replace=False)), 49]
        spatial_indices = np.linspace(0, 100, int(settings["spatial_points"]), dtype=int)
        positions = _query_positions(
            spatial_indices,
            float(settings.get("spatial_jitter_fraction", 0.0)),
            rng,
        )
        times = torch.tensor(time_indices / 49.0, dtype=torch.float64)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(
            fit_arrays["initial"][chosen], fit_arrays["control"][chosen], 2,
            times=times, positions=positions,
        )
        fields_at_times = fit_arrays["fields"][chosen][:, :, :, time_indices]
        fields = (
            interpolate(fields_at_times, source_grid, positions)
            if settings.get("spatial_jitter_fraction", 0.0)
            else fields_at_times[:, :, :, :, spatial_indices]
        )
        loss_settings, loss_schedule_phase = _resolve_loss_settings(settings, step, UPDATES)
        base_losses = joint_loss(
            prediction,
            fit_arrays["states"][chosen],
            model.feature_scale,
            field_truth=fields,
            field_scale=model.decoder.field_scale,
            positions=positions,
            gradient_weight=loss_settings["gradient_weight"],
            curvature_weight=loss_settings["curvature_weight"],
            curvature_channel_weights=loss_settings.get("curvature_channel_weights"),
            field_channel_weights=loss_settings.get("field_channel_weights"),
            times=times,
            entry_time_weight=loss_settings.get("entry_time_weight", 0.0),
            entry_time_channel_weights=loss_settings.get("entry_time_channel_weights"),
            late_time_weight=loss_settings.get("late_time_weight", 0.0),
            late_time_channel_weights=loss_settings.get("late_time_channel_weights"),
            late_time_start=loss_settings.get("late_time_start", 0.0),
            late_time_sample_weights=None,
            late_time_additive_weight=loss_settings.get("late_time_additive_weight", 0.0),
            late_time_additive_start=loss_settings.get("late_time_additive_start", 0.0),
            late_time_additive_channel_weights=loss_settings.get("late_time_additive_channel_weights"),
            late_time_additive_sample_weights=None,
            entry_field_weight=loss_settings.get("entry_field_weight", 0.0),
            state_block_weights=loss_settings.get("state_block_weights"),
            state_stage_weights=loss_settings.get("state_stage_weights"),
        )
        auxiliary = _late_field_combo_loss(
            prediction, fields, model, times,
            [fit_ids[i] for i in chosen],
            auxiliary_objectives or ({
                "channel": auxiliary_channel,
                "start_fraction": LATE_START,
                "weight": 1.0,
            },),
            positions=positions,
        )
        entry_scaled = (
            prediction["fields"][:, :, :, 0] - fields[:, :, :, 0]
        ) / model.decoder.field_scale[None, None, :, None]
        entry_objective = entry_scaled.square().mean()
        if strength == 0.0:
            base_losses["total"].backward()
            report = {
                "projected": False,
                "base_auxiliary_cosine": None,
                "base_norm": None,
                "auxiliary_norm": None,
                "projection_coefficient": 0.0,
            }
        else:
            base_gradients = torch.autograd.grad(
                base_losses["total"], params, retain_graph=True, allow_unused=True,
            )
            protected_gradients = [base_gradients]
            if protect_entry:
                protected_gradients.append(torch.autograd.grad(
                    entry_objective, params, retain_graph=True, allow_unused=True,
                ))
            for index, protected_objective in enumerate(tuple(protected_auxiliary_objectives or ())):
                protected_value = _late_field_combo_loss(
                    prediction, fields, model, times,
                    [fit_ids[i] for i in chosen],
                    (protected_objective,),
                    positions=positions,
                )
                protected_gradients.append(torch.autograd.grad(
                    protected_value, params, retain_graph=True, allow_unused=True,
                ))
            auxiliary_gradients = torch.autograd.grad(
                auxiliary, params, retain_graph=False, allow_unused=True,
            )
            if allowed_parameter_modules is not None:
                auxiliary_gradients = _mask_auxiliary_gradients(
                    auxiliary_gradients,
                    params,
                    parameter_modules,
                    allowed_parameter_modules,
                )
            if protect_entry:
                updates, report = project_auxiliary_against_protected_gradients(
                    protected_gradients, auxiliary_gradients, strength,
                )
            else:
                updates, report = project_conflicting_auxiliary_gradient(
                    base_gradients, auxiliary_gradients, strength,
                )
            for parameter, update in zip(params, updates):
                parameter.grad = None if update is None else update.detach().clone()
            if report["projected"]:
                projection_count += 1
            base_auxiliary_cosine = report.get("base_auxiliary_cosine")
            if base_auxiliary_cosine is None:
                cosines = report.get("protected_auxiliary_cosines_before", [])
                base_auxiliary_cosine = cosines[0] if cosines else None
            if base_auxiliary_cosine is not None:
                projection_cosines.append(float(base_auxiliary_cosine))
        if strength == 0.0:
            base_auxiliary_cosine = None
            projection_coefficient = 0.0
        else:
            base_auxiliary_cosine = report.get("base_auxiliary_cosine")
            if base_auxiliary_cosine is None:
                cosines = report.get("protected_auxiliary_cosines_before", [])
                base_auxiliary_cosine = cosines[0] if cosines else None
            projection_coefficient = float(report.get("projection_coefficient", 0.0))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({
            "update": step + 1,
            "train_case_ids": [fit_ids[i] for i in chosen],
            "time_indices": time_indices.tolist(),
            "position_indices": spatial_indices.tolist(),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "gradient_norm_before_clip": float(norm),
            "base_total": float(base_losses["total"].detach()),
            auxiliary_history_key: float(auxiliary.detach()),
            "projection_strength": strength,
            "projection_applied": bool(report["projected"]),
            "base_auxiliary_cosine": base_auxiliary_cosine,
            "projection_coefficient": projection_coefficient,
            "entry_auxiliary_cosine": (
                report.get("protected_auxiliary_cosines_before", [None, None])[1]
                if protect_entry and strength != 0.0 else None
            ),
            "protected_auxiliary_cosines": (
                report.get("protected_auxiliary_cosines_before", [])[2:]
                if protected_auxiliary_objectives and strength != 0.0 else None
            ),
            "loss_schedule_phase": loss_schedule_phase,
        })
    elapsed = time.perf_counter() - started
    model.eval()
    times = torch.linspace(0.0, 1.0, 10, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 51, dtype=torch.float64)
    with torch.no_grad():
        execution = model(
            fit_arrays["initial"][:1], fit_arrays["control"][:1], 3,
            times=times, positions=positions,
        )
    model.save(destination / "model.pt", metadata={
        "status": "gradient_surgery_continuation_candidate",
        "candidate": candidate,
        "projection_strength": strength,
        "seed": seed,
        "source_checkpoint_sha256": sha(source_model),
        "data_sha256": hashes,
        "candidate_promoted": False,
    })
    loaded = HierarchicalStateOperator.load(destination / "model.pt")
    with torch.no_grad():
        replay = loaded(
            fit_arrays["initial"][:1], fit_arrays["control"][:1], 3,
            times=times, positions=positions,
        )
    for key in ("states", "fields", "final_memory"):
        torch.testing.assert_close(execution[key], replay[key], rtol=0, atol=0)
    with (destination / "training_state.pt").open("xb") as handle:
        torch.save({
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "numpy_rng_json": json.dumps(rng.bit_generator.state),
            "completed_updates": UPDATES,
            "source_training_state_sha256": sha(source_state),
        }, handle)
    np.savez_compressed(
        destination / "execution_arrays.npz",
        states=execution["states"].numpy(),
        fields=execution["fields"].numpy(),
        final_memory=execution["final_memory"].numpy(),
        initial=fit_arrays["initial"][:1].numpy(),
        control=fit_arrays["control"][:1].numpy(),
        times=times.numpy(),
        positions=positions.numpy(),
    )
    write(destination / "history.json", history)
    summary = {
        "candidate": candidate,
        "projection_strength": strength,
        "seed": seed,
        "training_seconds": elapsed,
        "updates": UPDATES,
        "projection_count": projection_count,
        "mean_conflicting_cosine": float(np.mean(projection_cosines)) if projection_cosines else None,
        "auxiliary_parameter_modules": (
            sorted(allowed_parameter_modules) if allowed_parameter_modules is not None else None
        ),
        "checkpoint_replay_exact": True,
        "candidate_promoted": False,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }
    write(destination / "run_summary.json", summary)
    return summary


def _branch_validation(model_path: Path, arrays: dict, validation_arrays: dict,
                       validation_ids: list[str], auxiliary_channel: int = 0) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    result = {
        "base": _score(model, validation_arrays, validation_ids),
        "temporal": _temporal_score(model, validation_arrays, validation_ids),
        "recAS_late_sma_K": _recas_late_sma_score(model, validation_arrays, validation_ids),
    }
    if auxiliary_channel == 1:
        result["recAS_late_htf_K"] = _recas_late_field_score(
            model, validation_arrays, validation_ids, 1,
        )
    return result


def run(output: Path = DEFAULT_OUTPUT, updates: int = UPDATES,
        batch_cases: int = BATCH_CASES, lr: float = CONTINUATION_LR) -> dict:
    if output.exists():
        raise FileExistsError("Use a new gradient-surgery experiment directory")
    if updates != UPDATES or batch_cases != BATCH_CASES or lr != CONTINUATION_LR:
        raise ValueError("This registered screen has a fixed continuation budget")
    source_protocol = _load_source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training snapshot split changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    settings = copy.deepcopy(source_protocol["candidates"]["protected_state_control"])
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_continuation",
        "experiment": "hro_gradient_surgery_screen_20261127_r1",
        "candidates": CANDIDATES,
        "seeds": list(SEEDS),
        "appended_updates_per_branch": UPDATES,
        "batch_cases": BATCH_CASES,
        "learning_rate": CONTINUATION_LR,
        "source_run": SOURCE_RUN.relative_to(ROOT).as_posix(),
        "source_control_settings": settings,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "data_sha256": hashes,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "selection_gates": {
            "state_block_regression_fraction_max": 0.05,
            "entry_sma_and_htf_non_regression": True,
            "recA_and_recAS_future_field_non_regression": True,
            "recAS_late_sma_mean_improves_or_preserved": True,
            "recAS_late_sma_three_seed_non_regression": True,
            "exact_checkpoint_replay": True,
        },
        "source_code_sha256": {
            "examples/hro_gradient_surgery_screen.py": sha(ROOT / "examples/hro_gradient_surgery_screen.py"),
            "SciML/models/v13/gradient_surgery.py": sha(ROOT / "SciML/models/v13/gradient_surgery.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "source_run_protocol_sha256": sha(SOURCE_RUN / "protocol.json"),
        "source_run_summary_sha256": sha(SOURCE_RUN / "summary.json"),
        "source_checkpoint_sha256": {
            str(seed): {
                "model": sha(_source_paths(seed)[0]),
                "training_state": sha(_source_paths(seed)[1]),
            }
            for seed in SEEDS
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "interpretation_limit": (
            "A selected candidate is a screened continuation only; it does not "
            "replace the default checkpoint without a separate promotion review."
        ),
    }
    write(output / "protocol.json", protocol)
    rows = {candidate: [] for candidate in CANDIDATES}
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, strength in CANDIDATES.items():
            for seed in SEEDS:
                source_model, source_state = _source_paths(seed)
                destination = output / candidate / f"s{seed}"
                branch_summaries[f"{candidate}/s{seed}"] = _run_branch(
                    destination, candidate, strength, seed, arrays, all_ids,
                    hashes, settings, source_model, source_state,
                )
                validation = _branch_validation(destination / "model.pt", arrays, validation_arrays, list(VALIDATION_CASE_IDS))
                write(destination / "validation.json", validation)
                rows[candidate].append(validation)
    aggregate = _aggregate_results(rows, SEEDS)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_gradient_surgery_screening",
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "aggregate": aggregate,
        "gates": gates,
        "branch_summaries": branch_summaries,
        "total_seconds": float(time.perf_counter() - started),
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "selected_candidate": gates["selected_candidate"],
        "total_seconds": summary["total_seconds"],
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }


def _verify_execution(destination: Path, model: HierarchicalStateOperator) -> None:
    arrays = np.load(destination / "execution_arrays.npz")
    initial = torch.tensor(arrays["initial"])
    control = torch.tensor(arrays["control"])
    times = torch.tensor(arrays["times"])
    positions = torch.tensor(arrays["positions"])
    with torch.no_grad():
        replay = model(initial, control, 3, times=times, positions=positions)
    np.testing.assert_array_equal(replay["states"].numpy(), arrays["states"])
    np.testing.assert_array_equal(replay["fields"].numpy(), arrays["fields"])
    np.testing.assert_array_equal(replay["final_memory"].numpy(), arrays["final_memory"])


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    # The training run fixes both PyTorch and BLAS to one thread.  Reapply the
    # same execution contract before demanding bitwise checkpoint replay;
    # otherwise a multi-threaded reduction can differ by one ULP across
    # processes even when the checkpoint and inputs are unchanged.
    torch.set_num_threads(1)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot checksum changed")
    validation_arrays = _case_subset(arrays, all_ids, protocol["validation_case_ids"])
    rows = {candidate: [] for candidate in protocol["candidates"]}
    replay_count = 0
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            for seed in protocol["seeds"]:
                destination = output / candidate / f"s{seed}"
                model = HierarchicalStateOperator.load(destination / "model.pt")
                _verify_execution(destination, model)
                saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
                replay = _branch_validation(model_path=destination / "model.pt", arrays=arrays,
                                            validation_arrays=validation_arrays,
                                            validation_ids=protocol["validation_case_ids"])
                if replay != saved:
                    raise ValueError(f"Validation replay mismatch: {candidate}/s{seed}")
                branch_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
                if branch_protocol["source_checkpoint_sha256"] != protocol["source_checkpoint_sha256"][str(seed)]["model"]:
                    raise ValueError(f"Source checkpoint mismatch: {candidate}/s{seed}")
                rows[candidate].append(saved)
                replay_count += 1
    aggregate = _aggregate_results(rows, tuple(protocol["seeds"]))
    gates = _gate(aggregate)
    if aggregate != summary["aggregate"]:
        raise ValueError("Aggregate validation mismatch")
    if gates != summary["gates"]:
        raise ValueError("Gate validation mismatch")
    if summary.get("candidate_promoted"):
        raise ValueError("Screening result must not promote a default checkpoint")
    return {
        "status": "verified_hro_gradient_surgery_screening",
        "checkpoint_replays": replay_count,
        "scores_recomputed": True,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "selected_candidate": gates["selected_candidate"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

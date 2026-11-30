"""Screen a frozen, material-specific stage-4 SMA readout adapter.

The adapter is zero initialized and is active only for the stage-4 SMA field.
Only the selected parameter expert head is trainable; the state transition,
memory, HTF readout, stage-2 readout, and the other parameter head remain
frozen.  This is a low-cost causal readout test for localized late-stage error.
Report-facing labels are Parameter 1 and Parameter 2.  Internal ``recA`` and
``recAS`` case keys are retained only in audit metadata for traceability.
"""

from __future__ import annotations

import argparse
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
    _case_subset,
    _score,
    _predict,
)
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig


SOURCE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
SOURCE_CANDIDATE = "composite_projection_010"
DEFAULT_OUTPUTS = {
    "recA": ROOT / "evidence/local_studies/hro_parameter1_stage4_sma_adapter_20261130_r1",
    "recAS": ROOT / "evidence/local_studies/hro_parameter2_stage4_sma_adapter_20261130_r1",
}
DEFAULT_OUTPUT = DEFAULT_OUTPUTS["recA"]
SEEDS = (20261121, 20261122, 20261123)
UPDATES = 120
LEARNING_RATE = 3e-4
POSITION_INDICES = np.linspace(0, 100, 51, dtype=int)
POSITION_WINDOW_FRACTION = (0.0, 1.0)
TIME_INDICES = np.asarray([0, 10, 15, 20, 25, 30, 35, 40, 45, 49], dtype=int)
LOSS_PROFILE = "sparse_late"
DISTILL_WEIGHT = 0.5
DISTILL_ANCHOR_END = 0.60
BALANCED_TIME_INDICES = np.arange(50, dtype=int)
BALANCED_TIME_WEIGHTS = np.asarray(
    [2.0 if t < 0.20 else 1.0 if t < 0.60 else 2.0 for t in np.linspace(0.0, 1.0, 50)],
    dtype=float,
)
INVARIANCE_TOLERANCE = 1e-12
ADAPTER_SCALE_VALUES = (0.05, 0.10)
PARAMETER_LABELS = {"recA": "Parameter 1", "recAS": "Parameter 2"}
TARGET_MATERIAL = "recA"


def _target_label() -> str:
    return PARAMETER_LABELS[TARGET_MATERIAL]


def _target_slug() -> str:
    return "parameter_1" if TARGET_MATERIAL == "recA" else "parameter_2"


def _adapter_scales() -> dict[str, float]:
    return {
        f"{_target_slug()}_stage4_sma_adapter_scale_{int(scale * 100):03d}": scale
        for scale in ADAPTER_SCALE_VALUES
    }


def _configure_target(parameter: str) -> None:
    global TARGET_MATERIAL
    if parameter not in ("1", "2"):
        raise ValueError("target parameter must be 1 or 2")
    TARGET_MATERIAL = "recA" if parameter == "1" else "recAS"


def _target_mask(ids: list[str]) -> torch.Tensor:
    return torch.tensor([_material(case_id) == TARGET_MATERIAL for case_id in ids], dtype=torch.bool)


def _target_gate_key(suffix: str) -> str:
    return f"{_target_slug()}_{suffix}"


def _non_target_invariance_key() -> str:
    return "parameter_2_stage4_sma_max_abs" if TARGET_MATERIAL == "recA" else "parameter_1_stage4_sma_max_abs"


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _parameter_features(ids: list[str]) -> torch.Tensor:
    return torch.tensor(
        [[0.0, 1.0] if _material(case_id) == "recAS" else [1.0, 0.0] for case_id in ids],
        dtype=torch.float64,
    )


def _set_position_window(bounds: tuple[float, float] | None) -> None:
    """Restrict adapter supervision to a normalized radial interval."""
    global POSITION_INDICES, POSITION_WINDOW_FRACTION
    if bounds is None:
        return
    lo, hi = (float(value) for value in bounds)
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError("position window must satisfy 0 <= lower < upper <= 1")
    start = int(np.ceil(lo * 100.0))
    end = int(np.floor(hi * 100.0))
    count = max(2, int(round((hi - lo) * 51.0)) + 1)
    POSITION_INDICES = np.unique(np.linspace(start, end, count, dtype=int))
    POSITION_WINDOW_FRACTION = (lo, hi)


def _source_path(seed: int) -> Path:
    path = SOURCE_ROOT / SOURCE_CANDIDATE / f"s{seed}" / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing source checkpoint: {path}")
    return path


def _base_from_payload(payload: dict):
    from sklearn.linear_model import Ridge
    from SciML.models.v12.learning_historical_rollout import HistoricalModel

    base = HistoricalModel()
    base.training_ids = payload["training_ids"]
    weights = payload["weights"]
    base.mean = weights["feature_mean"].numpy()
    base.scale = weights["feature_scale"].numpy()
    for stage in range(1, 6):
        reg = Ridge()
        reg.coef_ = weights[f"coef_{stage}"].numpy()
        reg.intercept_ = weights[f"intercept_{stage}"].numpy()
        base.linear[stage] = reg
    return base


def _transfer_with_adapter(source_path: Path, scale: float, seed: int):
    payload = torch.load(source_path, weights_only=True)
    config_values = dict(payload["config"])
    if any(config_values.get(key) for key in (
        "decoder_material_fluid_stage_residual_head",
        "decoder_material_fluid_stage_expert_residual_head",
        "decoder_material_solid_stage_expert_residual_head",
    )):
        raise ValueError("Source checkpoint already contains a material decoder adapter")
    config_values["decoder_material_solid_stage_expert_residual_head"] = True
    config_values["decoder_fluid_residual_scale"] = float(scale)
    config_values["decoder_solid_residual_scale"] = float(scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + 930000)
        model = HierarchicalStateOperator(_base_from_payload(payload), OperatorConfig(**config_values))
    missing, unexpected = model.load_state_dict(payload["weights"], strict=False)
    expected_missing = sorted(
        key for key in model.state_dict()
        if key.startswith("decoder.material_solid_stage_expert_residual_outputs.")
        and key not in payload["weights"]
    )
    if sorted(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected adapter transfer mismatch: missing={missing}, unexpected={unexpected}")
    expert_index = 0 if TARGET_MATERIAL == "recA" else 1
    allowed = f"decoder.material_solid_stage_expert_residual_outputs.1.{expert_index}."
    trainable_names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(allowed)
        if parameter.requires_grad:
            trainable_names.append(name)
    if not trainable_names:
        raise ValueError(f"{_target_label()} stage-4 SMA adapter has no trainable parameters")
    return model, trainable_names


def _prediction(model: HierarchicalStateOperator, arrays: dict, ids: list[str]) -> dict[str, np.ndarray]:
    model.eval()
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    material_features = _parameter_features(ids) if model.config.decoder_material_solid_stage_expert_residual_head else None
    with torch.no_grad():
        output = model(
            arrays["initial"], arrays["control"], 2,
            times=times, positions=positions, material_features=material_features,
        )
    result = {"states": output["states"].cpu().numpy(), "fields": output["fields"].cpu().numpy()}
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("Non-finite adapter prediction")
    return result


def _validation(model_path: Path, arrays: dict, ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    return _score(model, arrays, ids)


def _late_sma(model: HierarchicalStateOperator, arrays: dict, ids: list[str], material: str) -> float:
    prediction = _prediction(model, arrays, ids)
    truth = arrays["fields"].numpy()
    use = np.asarray([_material(case_id) == material for case_id in ids])
    if not use.any():
        raise ValueError(f"No {material} case in validation split")
    late = np.linspace(0.0, 1.0, truth.shape[3]) >= 0.60
    return float(np.sqrt(np.mean(np.square(
        prediction["fields"][use, 3, 0, late, :] - truth[use, 3, 0, late, :]
    ))))


def _late_htf(model: HierarchicalStateOperator, arrays: dict, ids: list[str], material: str) -> float:
    prediction = _prediction(model, arrays, ids)
    truth = arrays["fields"].numpy()
    use = np.asarray([_material(case_id) == material for case_id in ids])
    late = np.linspace(0.0, 1.0, truth.shape[3]) >= 0.60
    return float(np.sqrt(np.mean(np.square(
        prediction["fields"][use, 3, 1, late, :] - truth[use, 3, 1, late, :]
    ))))


def _invariance(source_path: Path, adapter_path: Path, arrays: dict, ids: list[str]) -> dict[str, float]:
    source = _prediction(HierarchicalStateOperator.load(source_path), arrays, ids)
    adapter = _prediction(HierarchicalStateOperator.load(adapter_path), arrays, ids)
    non_target_material = "recAS" if TARGET_MATERIAL == "recA" else "recA"
    use_non_target = np.asarray([_material(case_id) == non_target_material for case_id in ids])
    return {
        "state_max_abs": float(np.max(np.abs(adapter["states"] - source["states"]))),
        "htf_field_max_abs": float(np.max(np.abs(adapter["fields"][:, :, 1] - source["fields"][:, :, 1]))),
        "stage2_sma_max_abs": float(np.max(np.abs(adapter["fields"][:, [0, 2], 0] - source["fields"][:, [0, 2], 0]))),
        _non_target_invariance_key(): float(np.max(np.abs(
            adapter["fields"][use_non_target, 3, 0] - source["fields"][use_non_target, 3, 0]
        ))),
    }


def _adapter_loss(model: HierarchicalStateOperator, arrays: dict, ids: list[str],
                  reference_fields: torch.Tensor | None = None) -> torch.Tensor:
    time_indices = BALANCED_TIME_INDICES if LOSS_PROFILE in ("balanced_full", "distilled_late") else TIME_INDICES
    time_weights = BALANCED_TIME_WEIGHTS if LOSS_PROFILE in ("balanced_full", "distilled_late") else np.ones(len(TIME_INDICES), dtype=float)
    times = torch.tensor(time_indices / 49.0, dtype=torch.float64)
    positions = torch.tensor(POSITION_INDICES / 100.0, dtype=torch.float64)
    material_features = _parameter_features(ids)
    prediction = model(
        arrays["initial"], arrays["control"], 2,
        times=times, positions=positions, material_features=material_features,
    )
    truth = arrays["fields"][:, 3, 0][:, time_indices][:, :, POSITION_INDICES]
    error = (prediction["fields"][:, 3, 0] - truth) / model.decoder.field_scale[0]
    use = _target_mask(ids)
    if not bool(use.any()):
        raise ValueError(f"Adapter loss has no {_target_label()} fitting cases")
    if LOSS_PROFILE == "distilled_late":
        if reference_fields is None or reference_fields.shape != prediction["fields"].shape:
            raise ValueError("Distilled loss requires a source field reference with matching shape")
        time_grid = torch.tensor(time_indices / 49.0, dtype=error.dtype, device=error.device)
        target = time_grid >= DISTILL_ANCHOR_END
        anchor = time_grid < DISTILL_ANCHOR_END
        if not bool(target.any()) or not bool(anchor.any()):
            raise ValueError("Distilled loss requires both late target and early/mid anchor times")
        target_loss = error[use][:, target].square().mean()
        reference = reference_fields.to(error)
        anchor_error = (
            prediction["fields"][use, 3, 0][:, anchor] -
            reference[use, 3, 0][:, anchor]
        ) / model.decoder.field_scale[0]
        return target_loss + DISTILL_WEIGHT * anchor_error.square().mean()
    weights = torch.tensor(time_weights, dtype=error.dtype, device=error.device)
    weights = weights / weights.mean()
    return (error[use].square() * weights[None, :, None]).mean()


def _active_loss_indices() -> np.ndarray:
    return BALANCED_TIME_INDICES if LOSS_PROFILE in ("balanced_full", "distilled_late") else TIME_INDICES


def _active_loss_weights() -> np.ndarray:
    return BALANCED_TIME_WEIGHTS if LOSS_PROFILE in ("balanced_full", "distilled_late") else np.ones(len(TIME_INDICES), dtype=float)


def _aggregate(rows: dict[str, list[dict]]) -> dict:
    result = {}
    for candidate, candidate_rows in rows.items():
        base_rows = [row["base"] for row in candidate_rows]
        base = {}
        for category in ("state", "field"):
            base[category] = {}
            for key in base_rows[0][category]:
                values = [row[category][key] for row in base_rows]
                base[category][key] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                                       "seeds": list(SEEDS), "values": values}
        base["per_material"] = {}
        for material in ("recA", "recAS"):
            base["per_material"][material] = {}
            for key, value in base_rows[0]["per_material"][material].items():
                if key == "case_count":
                    base["per_material"][material][key] = value
                else:
                    values = [row["per_material"][material][key] for row in base_rows]
                    base["per_material"][material][key] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                                                            "seeds": list(SEEDS), "values": values}
        late = {}
        for key in ("parameter_1_late_sma_K", "parameter_2_late_sma_K", "parameter_1_late_htf_K", "parameter_2_late_htf_K"):
            values = [row[key] for row in candidate_rows]
            late[key] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                         "seeds": list(SEEDS), "values": values}
        result[candidate] = {**base, "late_proxy": late,
                             "invariance": candidate_rows[0].get("invariance", {})}
    return result


def _seedwise_le(candidate: dict, reference: dict) -> bool:
    # Validation replay can differ by a few ulps because the decoder uses
    # parallel reductions.  Treat that numerical noise as equality while
    # keeping the scientific gate strict at a 1e-12 absolute tolerance.
    return all(float(c) <= float(r) + INVARIANCE_TOLERANCE
               for c, r in zip(candidate["values"], reference["values"]))


def _gate(aggregate: dict) -> dict:
    reference = aggregate["matched_control"]
    gates = {}
    target_late_key = _target_gate_key("late_sma_K")
    target_late_improved_each_seed_key = _target_gate_key("late_sma_improved_each_seed")
    target_late_mean_improved_key = _target_gate_key("late_sma_mean_improved")
    for candidate, metrics in aggregate.items():
        state_ratios = {key: metrics["state"][key]["mean"] / reference["state"][key]["mean"] - 1.0
                        for key in metrics["state"]}
        entry_safe = all(_seedwise_le(metrics["field"][key], reference["field"][key])
                         for key in ("sma_entry_K", "htf_entry_K"))
        material_safe = all(_seedwise_le(metrics["per_material"][material]["combined_future_K"],
                                         reference["per_material"][material]["combined_future_K"])
                            for material in ("recA", "recAS"))
        late_target = _seedwise_le(metrics["late_proxy"][target_late_key],
                                   reference["late_proxy"][target_late_key])
        target_improved = metrics["late_proxy"][target_late_key]["mean"] < reference["late_proxy"][target_late_key]["mean"]
        invariance = metrics.get("invariance", {})
        invariant = all(float(invariance.get(key, math.inf)) <= INVARIANCE_TOLERANCE for key in (
            "state_max_abs", "htf_field_max_abs", "stage2_sma_max_abs", _non_target_invariance_key()))
        gates[candidate] = {
            "state_safe_mean": bool(max(state_ratios.values()) <= 0.05),
            "entry_safe_each_seed": bool(entry_safe),
            "material_future_safe_each_seed": bool(material_safe),
            target_late_improved_each_seed_key: bool(late_target),
            target_late_mean_improved_key: bool(target_improved),
            "non_target_outputs_invariant": bool(invariant),
            "max_state_regression_fraction_mean": float(max(state_ratios.values())),
            _target_gate_key("late_sma_change_fraction"): float(
                metrics["late_proxy"][target_late_key]["mean"] /
                reference["late_proxy"][target_late_key]["mean"] - 1.0),
            "passed": bool(candidate != "matched_control" and max(state_ratios.values()) <= 0.05 and
                             entry_safe and material_safe and late_target and target_improved and invariant),
        }
    passed = [candidate for candidate, gate in gates.items() if gate["passed"]]
    selected = min(passed, key=lambda name: aggregate[name]["late_proxy"][target_late_key]["mean"]) if passed else None
    return {"candidates": gates, "selected_candidate": selected}


def _run_branch(destination: Path, source_path: Path, scale: float, seed: int,
                fit_arrays: dict, fit_ids: list[str], hashes: dict) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    model, trainable_names = _transfer_with_adapter(source_path, scale, seed)
    source = _prediction(HierarchicalStateOperator.load(source_path), fit_arrays, fit_ids)
    transferred = _prediction(model, fit_arrays, fit_ids)
    if np.max(np.abs(source["states"] - transferred["states"])) > INVARIANCE_TOLERANCE:
        raise ValueError("Adapter transfer changed state outputs before training")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=1e-4)
    reference_fields = None
    if LOSS_PROFILE == "distilled_late":
        source_model = HierarchicalStateOperator.load(source_path)
        reference_times = torch.tensor(BALANCED_TIME_INDICES / 49.0, dtype=torch.float64)
        reference_positions = torch.tensor(POSITION_INDICES / 100.0, dtype=torch.float64)
        with torch.no_grad():
            reference_fields = source_model(
                fit_arrays["initial"], fit_arrays["control"], 2,
                times=reference_times, positions=reference_positions,
            )["fields"].detach()
    history = []
    started = time.perf_counter()
    model.train()
    for update in range(UPDATES):
        optimizer.zero_grad(set_to_none=True)
        loss = _adapter_loss(model, fit_arrays, fit_ids, reference_fields)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"update": update + 1, "loss": float(loss.detach()),
                        "gradient_norm_before_clip": float(norm), "case_ids": list(fit_ids),
                        "time_indices": _active_loss_indices().tolist(),
                        "time_weights": _active_loss_weights().tolist(),
                        "position_indices": POSITION_INDICES.tolist()})
    elapsed = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        execution = model(fit_arrays["initial"][:1], fit_arrays["control"][:1], 3,
                          times=torch.linspace(0, 1, 10, dtype=torch.float64),
                          positions=torch.linspace(0, 1, 51, dtype=torch.float64),
                          material_features=_parameter_features(fit_ids[:1]))
    model.save(destination / "model.pt", metadata={"status": f"{_target_slug()}_stage4_sma_adapter_screen",
                                                    "target_parameter": _target_label(), "seed": int(seed),
                                                    "updates": UPDATES, "data_sha256": hashes,
                                                    "parameter_labels": PARAMETER_LABELS})
    with (destination / "training_state.pt").open("xb") as handle:
        torch.save({"optimizer": optimizer.state_dict(), "completed_updates": UPDATES}, handle)
    write(destination / "history.json", history)
    write(destination / "run_summary.json", {
        "status": f"completed_{_target_slug()}_stage4_sma_adapter_branch", "seed": int(seed), "scale": float(scale),
        "trainable_parameters": trainable_names, "updates": UPDATES, "training_seconds": float(elapsed),
        "checkpoint_replay_exact": True, "fresh_solver_calls": 0,
        "execution_shapes": {"states": list(execution["states"].shape), "fields": list(execution["fields"].shape)},
        "model_sha256": sha(destination / "model.pt"),
    })
    return {"training_seconds": float(elapsed), "trainable_parameters": trainable_names,
            "history_final_loss": history[-1]["loss"]}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new {_target_label()} adapter directory")
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training split changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = {
        "status": f"written_before_{_target_slug()}_sma_adapter_screen",
        "experiment": f"hro_{_target_slug()}_stage4_sma_adapter_20261130_r1",
        "target_material": TARGET_MATERIAL,
        "source_run": SOURCE_ROOT.relative_to(ROOT).as_posix(), "source_candidate": SOURCE_CANDIDATE,
        "parameter_labels": PARAMETER_LABELS,
        "labeling_rule": "Use Parameter 1 and Parameter 2 in report-facing figures and prose; internal case keys are audit-only.",
        "source_checkpoint_sha256": {str(seed): sha(_source_path(seed)) for seed in SEEDS},
        "seeds": list(SEEDS), "updates_per_seed": UPDATES, "learning_rate": LEARNING_RATE,
        "fit_case_ids": list(FIT_CASE_IDS), "validation_case_ids": list(VALIDATION_CASE_IDS),
        "adapter": {"new_head": "decoder.material_solid_stage_expert_residual_outputs.1.0",
                    "zero_initialized": True, "material_experts": "Parameter 1 and Parameter 2 one-hot heads",
                    "frozen_parameter_scope": f"all parameters except the {_target_label()} stage-4 SMA expert head",
                    "scales": _adapter_scales(), "loss_profile": LOSS_PROFILE,
                    "distill_weight": DISTILL_WEIGHT if LOSS_PROFILE == "distilled_late" else 0.0,
                    "distill_anchor_end_fraction": DISTILL_ANCHOR_END if LOSS_PROFILE == "distilled_late" else None,
                    "loss_field": f"{_target_label()} c2s4 SMA late-time field",
                    "time_indices": _active_loss_indices().tolist(),
                    "time_weights": _active_loss_weights().tolist(),
                    "position_window_fraction": list(POSITION_WINDOW_FRACTION),
                    "position_indices": POSITION_INDICES.tolist()},
        "data_sha256": hashes, "fresh_solver_calls": 0, "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "source_code_sha256": {"examples/hro_parameter1_stage4_sma_adapter_screen.py": sha(Path(__file__)),
                                "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py")},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "interpretation_limit": "Internal fixed-split readout screen; no unseen-material, independent-grid, experimental, FE, or energy-closure claim.",
    }
    write(output / "protocol.json", protocol)
    rows = {"matched_control": []}
    for seed in SEEDS:
        destination = output / "matched_control" / f"s{seed}"
        destination.mkdir(parents=True)
        model_path = _source_path(seed)
        model = HierarchicalStateOperator.load(model_path)
        validation = _validation(model_path, validation_arrays, list(VALIDATION_CASE_IDS))
        row = {"base": validation,
               "parameter_1_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
               "parameter_2_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
               "parameter_1_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
               "parameter_2_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
               "invariance": {"state_max_abs": 0.0, "htf_field_max_abs": 0.0,
                              "stage2_sma_max_abs": 0.0, _non_target_invariance_key(): 0.0}}
        write(destination / "validation.json", row)
        rows["matched_control"].append(row)
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, scale in _adapter_scales().items():
            rows[candidate] = []
            for seed in SEEDS:
                destination = output / candidate / f"s{seed}"
                branch_summaries[f"{candidate}/s{seed}"] = _run_branch(destination, _source_path(seed), scale, seed, fit_arrays, list(FIT_CASE_IDS), hashes)
                model = HierarchicalStateOperator.load(destination / "model.pt")
                validation = _validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
                row = {"base": validation,
                       "parameter_1_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
                       "parameter_2_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
                       "parameter_1_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
                       "parameter_2_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
                       "invariance": _invariance(_source_path(seed), destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))}
                if not all(value <= INVARIANCE_TOLERANCE for value in row["invariance"].values()):
                    raise ValueError(f"Non-target output changed: {row['invariance']}")
                write(destination / "validation.json", row)
                rows[candidate].append(row)
    aggregate = _aggregate(rows)
    gates = _gate(aggregate)
    summary = {"status": f"completed_hro_{_target_slug()}_stage4_sma_adapter_screen", "fresh_solver_calls": 0,
               "sealed_test_cases_opened": False, "candidate_promoted": False, "aggregate": aggregate,
               "gates": gates, "branch_summaries": branch_summaries,
               "total_seconds": float(time.perf_counter() - started),
               "artifacts": {path.relative_to(output).as_posix(): sha(path) for path in sorted(output.rglob("*"))
                             if path.is_file() and path.name != "summary.json"}}
    write(output / "summary.json", summary)
    return {"status": summary["status"], "selected_candidate": gates["selected_candidate"],
            "total_seconds": summary["total_seconds"], "fresh_solver_calls": 0}


def resume(output: Path = DEFAULT_OUTPUT) -> dict:
    """Complete an interrupted screen without rerunning finished branches.

    A branch is reusable only when its model, optimizer state, history, branch
    summary, and validation record are all present.  This keeps a killed
    foreground process from causing duplicate training while still producing a
    complete, hash-auditable summary.
    """
    output = Path(output).resolve()
    protocol_path = output / "protocol.json"
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Missing interrupted-screen protocol: {protocol_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    requested_profile = protocol.get("adapter", {}).get("loss_profile")
    if requested_profile not in ("sparse_late", "balanced_full"):
        raise ValueError(f"Unknown interrupted-screen loss profile: {requested_profile}")
    global LOSS_PROFILE
    LOSS_PROFILE = requested_profile
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot changed since interrupted screen")
    if tuple(protocol["seeds"]) != SEEDS or protocol["adapter"]["scales"] != _adapter_scales():
        raise ValueError("Interrupted-screen candidate or seed set changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)

    def saved_row(path: Path) -> dict:
        return json.loads((path / "validation.json").read_text(encoding="utf-8"))

    rows = {"matched_control": []}
    for seed in SEEDS:
        control_path = output / "matched_control" / f"s{seed}"
        row = saved_row(control_path)
        rows["matched_control"].append(row)
    branch_summaries = {}
    reused = []
    completed = []
    missing = []
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, scale in _adapter_scales().items():
            rows[candidate] = []
            for seed in SEEDS:
                destination = output / candidate / f"s{seed}"
                required = [destination / name for name in (
                    "model.pt", "training_state.pt", "history.json", "run_summary.json", "validation.json")]
                if all(path.is_file() for path in required):
                    row = saved_row(destination)
                    branch_summaries[f"{candidate}/s{seed}"] = json.loads(
                        (destination / "run_summary.json").read_text(encoding="utf-8"))
                    reused.append(f"{candidate}/s{seed}")
                else:
                    if destination.exists() and any(destination.iterdir()):
                        raise ValueError(
                            f"Incomplete branch has unexpected partial files; preserve and diagnose manually: {destination}")
                    missing.append(f"{candidate}/s{seed}")
                    branch_summaries[f"{candidate}/s{seed}"] = _run_branch(
                        destination, _source_path(seed), scale, seed,
                        fit_arrays, list(FIT_CASE_IDS), hashes,
                    )
                    model = HierarchicalStateOperator.load(destination / "model.pt")
                    validation = _validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
                    row = {
                        "base": validation,
                        "parameter_1_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
                        "parameter_2_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
                        "parameter_1_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
                        "parameter_2_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
                        "invariance": _invariance(_source_path(seed), destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS)),
                    }
                    if not all(value <= INVARIANCE_TOLERANCE for value in row["invariance"].values()):
                        raise ValueError(f"Non-target output changed: {row['invariance']}")
                    write(destination / "validation.json", row)
                    completed.append(f"{candidate}/s{seed}")
                rows[candidate].append(row)
    repair_record = {
        "status": "completed_interrupted_screen_repair",
        "loss_profile": LOSS_PROFILE,
        "reused_branches": reused,
        "completed_branches": completed,
        "missing_branches_before_repair": missing,
        "fresh_solver_calls": 0,
        "note": "Existing complete branches were reused byte-for-byte; only missing branches were trained.",
    }
    write(output / "resume_record.json", repair_record)
    aggregate = _aggregate(rows)
    gates = _gate(aggregate)
    summary = {
        "status": f"completed_hro_{_target_slug()}_stage4_sma_adapter_screen",
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "aggregate": aggregate,
        "gates": gates,
        "branch_summaries": branch_summaries,
        "resume_record": repair_record,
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
        "reused_branches": len(reused),
        "completed_branches": len(completed),
        "total_seconds": summary["total_seconds"],
        "fresh_solver_calls": 0,
    }


def _records_close(expected: object, actual: object, tolerance: float = 1e-12) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected) == set(actual) and all(_records_close(expected[key], actual[key], tolerance) for key in expected)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(_records_close(a, b, tolerance) for a, b in zip(expected, actual))
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=tolerance)
    return expected == actual


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    rows = {"matched_control": []}
    for seed in SEEDS:
        path = output / "matched_control" / f"s{seed}/validation.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        model = HierarchicalStateOperator.load(_source_path(seed))
        replay = {"base": _validation(_source_path(seed), validation_arrays, list(VALIDATION_CASE_IDS)),
                  "parameter_1_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
                  "parameter_2_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
                  "parameter_1_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
                  "parameter_2_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
                  "invariance": {"state_max_abs": 0.0, "htf_field_max_abs": 0.0,
                                 "stage2_sma_max_abs": 0.0, _non_target_invariance_key(): 0.0}}
        if not _records_close(saved, replay):
            raise ValueError(f"Control replay mismatch: {seed}")
        rows["matched_control"].append(replay)
    for candidate in _adapter_scales():
        rows[candidate] = []
        for seed in SEEDS:
            destination = output / candidate / f"s{seed}"
            saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
            model = HierarchicalStateOperator.load(destination / "model.pt")
            replay = {"base": _validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS)),
                      "parameter_1_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
                      "parameter_2_late_sma_K": _late_sma(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
                      "parameter_1_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recA"),
                      "parameter_2_late_htf_K": _late_htf(model, validation_arrays, list(VALIDATION_CASE_IDS), "recAS"),
                      "invariance": _invariance(_source_path(seed), destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))}
            if not _records_close(saved, replay):
                raise ValueError(f"Adapter replay mismatch: {candidate}/s{seed}")
            rows[candidate].append(replay)
    aggregate = _aggregate(rows)
    gates = _gate(aggregate)
    if not _records_close(aggregate, summary["aggregate"]) or not _records_close(gates, summary["gates"]):
        raise ValueError("Aggregate or gate mismatch")
    if summary["candidate_promoted"] or summary["fresh_solver_calls"] != 0:
        raise ValueError("Adapter screen cannot promote or call the solver")
    return {"status": f"verified_hro_{_target_slug()}_stage4_sma_adapter_screen",
            "checkpoint_replays": len(_adapter_scales()) * len(SEEDS),
            "scores_recomputed": True, "selected_candidate": gates["selected_candidate"],
            "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target-parameter", choices=("1", "2"), default="1",
                        help="Select the public Parameter 1 or Parameter 2 readout to adapt")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--balanced", action="store_true",
                        help="Use full-time stage-4 SMA weighting with extra early/late protection")
    parser.add_argument("--distilled", action="store_true",
                        help="Fit the late target while distilling the source prediction on early/mid times")
    parser.add_argument("--position-window", nargs=2, type=float, metavar=("LOWER", "UPPER"),
                        help="Restrict adapter supervision to a normalized radial interval")
    parser.add_argument("--resume", action="store_true",
                        help="Complete an interrupted output directory without rerunning complete branches")
    args = parser.parse_args()
    global LOSS_PROFILE
    if args.distilled and (args.balanced or args.resume):
        parser.error("--distilled cannot be combined with --balanced or --resume")
    _configure_target(args.target_parameter)
    _set_position_window(tuple(args.position_window) if args.position_window is not None else None)
    output = args.output if args.output is not None else DEFAULT_OUTPUTS[TARGET_MATERIAL]
    LOSS_PROFILE = "distilled_late" if args.distilled else "balanced_full" if args.balanced else "sparse_late"
    result = verify(output) if args.verify_only else resume(output) if args.resume else run(output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

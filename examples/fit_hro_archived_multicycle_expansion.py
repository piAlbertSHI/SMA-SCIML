"""Matched HRO data-expansion study on an archived, reserved three-cycle cohort.

The reference and expanded models share one architecture and optimizer budget.
The reference uses eight two-cycle cases (four per public Parameter group); the
expanded fit adds the remaining two cases. Both models are evaluated once on
the two previously reserved three-cycle cases. No physical solver is called.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import platform
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from SciML.models.v12.learning_historical_rollout import BLOCKS, HistoricalModel, features, mask, scale_floor
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig, joint_loss


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1"
SOURCE_DATA = SOURCE_ROOT / "derived_multicycle_cases.npz"
SOURCE_AUDIT = SOURCE_ROOT / "audit.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_archived_multicycle_expansion_20261202_r1"
SEEDS = (20261121, 20261122, 20261123)
PARAMETERS = ("Parameter 1", "Parameter 2")
COHORTS = ("eight_case_reference", "ten_case_expanded")
UPDATES = 200
BATCH_CASES = 2
LEARNING_RATE = 3e-4
TIME_INDICES = None  # sampled deterministically from the registered RNG per update
SPACE_INDICES = np.linspace(0, 100, 26, dtype=int)
STATE_KEYS = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
              (2, 1), (2, 2), (2, 3), (2, 4), (2, 5),
              (3, 1), (3, 2), (3, 3), (3, 4),)
FIELD_KEYS_2C = ((1, 2), (1, 4), (2, 2), (2, 4))
FIELD_KEYS_3C = FIELD_KEYS_2C + ((3, 2), (3, 4))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def case_key(case_id: str) -> str:
    """Opaque stable identifier so internal archive keys do not enter reports."""
    return "case_" + hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:16]


def _validate_archive() -> tuple[dict[str, np.ndarray], dict]:
    audit = json.loads(SOURCE_AUDIT.read_text(encoding="utf-8"))
    expected = audit["derived_data"]["sha256"]
    if sha(SOURCE_DATA) != expected:
        raise ValueError("Derived multicycle archive does not match its audited hash")
    with np.load(SOURCE_DATA, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}

    required = {
        "2cycle_case_ids", "2cycle_parameter_labels", "2cycle_initial", "2cycle_control",
        "2cycle_state_before", "2cycle_state_after", "2cycle_transition_cycle",
        "2cycle_transition_stage", "2cycle_field_truth", "2cycle_field_cycle_stage",
        "3cycle_case_ids", "3cycle_parameter_labels", "3cycle_initial", "3cycle_control",
        "3cycle_state_before", "3cycle_state_after", "3cycle_transition_cycle",
        "3cycle_transition_stage", "3cycle_field_truth", "3cycle_field_cycle_stage",
    }
    if required - data.keys():
        raise ValueError(f"Missing archive arrays: {sorted(required - data.keys())}")
    if len(data["2cycle_case_ids"]) != 10 or len(data["3cycle_case_ids"]) != 2:
        raise ValueError("Expected ten two-cycle fit cases and two three-cycle holdouts")
    if set(data["2cycle_parameter_labels"].tolist()) != set(PARAMETERS):
        raise ValueError("The two-cycle archive must contain only the registered parameter groups")
    if set(data["3cycle_parameter_labels"].tolist()) != set(PARAMETERS):
        raise ValueError("The three-cycle holdout must contain both registered parameter groups")
    if any(np.count_nonzero(data[f"{cycle}cycle_parameter_labels"] == label) != expected_count
           for cycle, expected_count in (("2", 5), ("3", 1)) for label in PARAMETERS):
        raise ValueError("Unexpected parameter-group balance in the archived cohort")
    if not np.array_equal(data["2cycle_field_cycle_stage"], np.asarray(FIELD_KEYS_2C)):
        raise ValueError("Unexpected two-cycle field ordering")
    if not np.array_equal(data["3cycle_field_cycle_stage"], np.asarray(FIELD_KEYS_3C)):
        raise ValueError("Unexpected three-cycle field ordering")
    if data["2cycle_initial"].shape != (10, 515) or data["3cycle_initial"].shape != (2, 515):
        raise ValueError("Unexpected 515-state initial condition shape")
    if data["2cycle_state_after"].shape != (10, 9, 515) or data["3cycle_state_after"].shape != (2, 14, 515):
        raise ValueError("Unexpected state-transition shape")
    if data["2cycle_field_truth"].shape != (10, 4, 2, 50, 101):
        raise ValueError("Unexpected two-cycle field tensor shape")
    if data["3cycle_field_truth"].shape != (2, 6, 2, 50, 101):
        raise ValueError("Unexpected three-cycle field tensor shape")
    for prefix, ncase, nstep, keys in (("2cycle", 10, 9, ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 1), (2, 2), (2, 3), (2, 4))),
                                       ("3cycle", 2, 14, STATE_KEYS)):
        cycles = data[f"{prefix}_transition_cycle"]
        stages = data[f"{prefix}_transition_stage"]
        if cycles.shape != (ncase, nstep) or stages.shape != (ncase, nstep):
            raise ValueError(f"Unexpected {prefix} transition index shape")
        if not np.array_equal(np.stack((cycles[0], stages[0]), axis=-1), np.asarray(keys)):
            raise ValueError(f"Unexpected {prefix} transition ordering")
        if not np.isfinite(data[f"{prefix}_initial"]).all() or not np.isfinite(data[f"{prefix}_state_after"]).all():
            raise ValueError(f"Nonfinite {prefix} state values")
        if not np.isfinite(data[f"{prefix}_field_truth"]).all():
            raise ValueError(f"Nonfinite {prefix} field values")
        np.testing.assert_array_equal(data[f"{prefix}_state_before"][:, 0], data[f"{prefix}_initial"])
        np.testing.assert_array_equal(data[f"{prefix}_state_before"][:, 1:], data[f"{prefix}_state_after"][:, :-1])
        labels = data[f"{prefix}_parameter_labels"]
        for i, label in enumerate(labels):
            expected_context = np.array([1., 0.]) if label == PARAMETERS[0] else np.array([0., 1.])
            np.testing.assert_array_equal(data[f"{prefix}_control"][i, 5:7], expected_context)
    return data, audit


def _fixed_fit_indices(data: dict[str, np.ndarray]) -> tuple[list[int], list[int]]:
    """Select four cases per group by a fixed hash, before any fitting."""
    fit, expansion = [], []
    ids = data["2cycle_case_ids"].tolist()
    labels = data["2cycle_parameter_labels"].tolist()
    for label in PARAMETERS:
        candidates = [i for i, value in enumerate(labels) if value == label]
        candidates.sort(key=lambda i: hashlib.sha256(
            f"hro-archived-multicycle-eight-case-reference-v1:{ids[i]}".encode("utf-8")
        ).hexdigest())
        fit.extend(candidates[:4])
        expansion.append(candidates[4])
    return sorted(fit), sorted(expansion)


def _fit_prior(data: dict[str, np.ndarray], indices: list[int], seed: int) -> HistoricalModel:
    raw, delta, stages, sample_ids = [], [], [], []
    for i in indices:
        key = case_key(str(data["2cycle_case_ids"][i]))
        for j, (cycle, stage) in enumerate(zip(data["2cycle_transition_cycle"][i], data["2cycle_transition_stage"][i])):
            before = data["2cycle_state_before"][i, j]
            after = data["2cycle_state_after"][i, j]
            raw.append(features(before, data["2cycle_control"][i], int(stage)))
            delta.append(after - before)
            stages.append(int(stage))
            stage_name = "restart" if int(stage) == 5 else f"stage{int(stage)}"
            sample_ids.append(f"{key}:c{int(cycle)}:{stage_name}")
    raw, delta, stages = np.stack(raw), np.stack(delta), np.asarray(stages)
    base = HistoricalModel(seed)
    base.mean = raw.mean(axis=0)
    base.scale = np.maximum(raw.std(axis=0), scale_floor())
    base.training_ids = sample_ids
    x = (raw - base.mean) / base.scale
    for stage in range(1, 6):
        selected = stages == stage
        if not np.any(selected):
            raise ValueError(f"No training transitions for stage {stage}")
        base.linear[stage] = Ridge(alpha=1.).fit(x[selected], delta[selected][:, mask(stage)])
    return base


def _training_arrays(data: dict[str, np.ndarray], indices: list[int]) -> dict[str, torch.Tensor]:
    return {
        "initial": torch.as_tensor(data["2cycle_initial"][indices], dtype=torch.float64),
        "control": torch.as_tensor(data["2cycle_control"][indices], dtype=torch.float64),
        "states": torch.as_tensor(data["2cycle_state_after"][indices], dtype=torch.float64),
        "fields": torch.as_tensor(data["2cycle_field_truth"][indices], dtype=torch.float64),
    }


def _trainable_parameter_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        array = parameter.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _fit_one(data: dict[str, np.ndarray], indices: list[int], seed: int, destination: Path,
             source_hash: str) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    fit_ids = [case_key(str(data["2cycle_case_ids"][i])) for i in indices]
    arrays = _training_arrays(data, indices)
    torch.manual_seed(seed)
    initial_torch_rng_sha256 = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    base = _fit_prior(data, indices, seed)
    config = OperatorConfig()
    model = HierarchicalStateOperator(base, config)
    initial_trainable_parameter_sha256 = _trainable_parameter_sha256(model)
    field_delta = arrays["fields"] - arrays["fields"][:, :, :, 0:1]
    model.decoder.field_scale.copy_(field_delta.square().mean(dim=(0, 1, 3, 4)).sqrt().clamp_min(.1))
    frozen = {name: value.clone() for name, value in model.named_buffers()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    warmup = 20

    def learning_rate_factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, UPDATES - warmup)
        return .1 + .9 * .5 * (1. + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    rng = np.random.default_rng(seed)
    history = []
    gradient_coverage = None
    started = time.perf_counter()
    model.train()
    for step in range(UPDATES):
        chosen = np.sort(rng.choice(len(indices), size=BATCH_CASES, replace=False))
        time_indices = np.r_[0, np.sort(rng.choice(np.arange(1, 49), 6, replace=False)), 49]
        positions = torch.as_tensor(SPACE_INDICES / 100., dtype=torch.float64)
        times = torch.as_tensor(time_indices / 49., dtype=torch.float64)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(arrays["initial"][chosen], arrays["control"][chosen], 2,
                           times=times, positions=positions)
        field_truth = arrays["fields"][chosen][:, :, :, time_indices][:, :, :, :, SPACE_INDICES]
        losses = joint_loss(prediction, arrays["states"][chosen], model.feature_scale,
                            field_truth=field_truth, field_scale=model.decoder.field_scale,
                            positions=positions)
        losses["total"].backward()
        if step == 0:
            gradient_coverage = {
                name: any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                          and parameter.grad.abs().max() > 0 for parameter in module.parameters())
                for name, module in model.named_children()
            }
            if not all(gradient_coverage.values()):
                raise RuntimeError(f"HRO gradient coverage failed: {gradient_coverage}")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        history.append({
            "update": step + 1,
            "fit_case_keys": [fit_ids[int(i)] for i in chosen],
            "time_indices": time_indices.tolist(),
            "spatial_points": len(SPACE_INDICES),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "gradient_norm_before_clip": float(norm),
            **{name: float(value.detach()) for name, value in losses.items()},
        })
        optimizer.step()
        scheduler.step()
    elapsed = time.perf_counter() - started
    for name, value in model.named_buffers():
        if not torch.equal(value, frozen[name]):
            raise RuntimeError(f"Frozen training scale or coordinate buffer changed: {name}")
    model.eval()
    model.save(destination / "model.pt", metadata={
        "study": destination.parents[1].name,
        "cohort": destination.parent.name,
        "seed": seed,
        "fit_case_keys": fit_ids,
        "source_data_sha256": source_hash,
        "updates": UPDATES,
    })
    with (destination / "training_state.pt").open("xb") as stream:
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "numpy_rng_json": json.dumps(rng.bit_generator.state),
            "completed_updates": UPDATES,
        }, stream)
    write_json(destination / "history.json", history)
    fit_record = {
        "seed": seed,
        "torch_initial_rng_state_sha256": initial_torch_rng_sha256,
        "initial_trainable_parameter_sha256": initial_trainable_parameter_sha256,
        "fit_case_keys": fit_ids,
        "fit_count": len(indices),
        "training_transitions": int(len(indices) * 9),
        "training_field_samples": int(len(indices) * 4),
        "training_seconds": elapsed,
        "updates": UPDATES,
        "gradient_coverage": gradient_coverage,
        "parameter_report": model.parameter_report(),
        "final_sampled_loss": history[-1]["total"],
        "checkpoint_sha256": sha(destination / "model.pt"),
    }
    write_json(destination / "fit.json", fit_record)
    return fit_record


def _predict(model: HierarchicalStateOperator, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    initial = torch.as_tensor(data["3cycle_initial"], dtype=torch.float64)
    control = torch.as_tensor(data["3cycle_control"], dtype=torch.float64)
    times = torch.linspace(0., 1., 50, dtype=torch.float64)
    positions = torch.linspace(0., 1., 101, dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        result = model(initial, control, 3, times=times, positions=positions)
    expected_keys = list(STATE_KEYS)
    if result["keys"] != expected_keys:
        raise ValueError(f"Three-cycle state key mismatch: {result['keys']}")
    if result["field_keys"] != list(FIELD_KEYS_3C):
        raise ValueError(f"Three-cycle field key mismatch: {result['field_keys']}")
    states = result["states"].cpu().numpy()
    fields = result["fields"].cpu().numpy()
    if states.shape != (2, 14, 515) or fields.shape != (2, 6, 2, 50, 101):
        raise ValueError(f"Unexpected prediction shapes: states={states.shape}, fields={fields.shape}")
    if not np.isfinite(states).all() or not np.isfinite(fields).all():
        raise ValueError("Nonfinite three-cycle prediction")
    return {"states": states, "fields": fields}


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _score(prediction: dict[str, np.ndarray], data: dict[str, np.ndarray]) -> dict:
    state_truth = data["3cycle_state_after"]
    field_truth = data["3cycle_field_truth"]
    result = {"state": {}, "field": {}, "per_case": {}}
    cycles = data["3cycle_transition_cycle"]
    stages = data["3cycle_transition_stage"]
    for cycle in (1, 2, 3):
        for stage in (1, 2, 3, 4, 5):
            use = np.flatnonzero((cycles[0] == cycle) & (stages[0] == stage))
            if not len(use):
                continue
            name = f"c{cycle}s{stage}"
            result["state"][name] = {"case_count": 2, **{
                block: _rmse(prediction["states"][:, use, section] - state_truth[:, use, section])
                for block, section in BLOCKS.items()
            }}
            for case_index in range(2):
                case_result = result["per_case"].setdefault(case_key(str(data["3cycle_case_ids"][case_index])),
                                                             {"state": {}, "field": {}})
                case_result["state"][name] = {
                    block: _rmse(prediction["states"][case_index, use, section] - state_truth[case_index, use, section])
                    for block, section in BLOCKS.items()
                }
        for stage in (2, 4):
            field_index = FIELD_KEYS_3C.index((cycle, stage))
            name = f"c{cycle}s{stage}"
            error = prediction["fields"][:, field_index, :, 1:, :] - field_truth[:, field_index, :, 1:, :]
            result["field"][name] = {
                "case_count": 2,
                "sma_K": _rmse(error[:, 0]),
                "htf_K": _rmse(error[:, 1]),
            }
            for case_index in range(2):
                case_result = result["per_case"].setdefault(case_key(str(data["3cycle_case_ids"][case_index])),
                                                             {"state": {}, "field": {}})
                case_result["field"][name] = {
                    "sma_K": _rmse(error[case_index, 0]),
                    "htf_K": _rmse(error[case_index, 1]),
                }
    return result


def _plot_c3s4_error_maps(predictions: dict[str, dict[int, dict[str, np.ndarray]]], data: dict[str, np.ndarray],
                          output: Path) -> dict[str, str]:
    """Use the first pre-registered seed for a descriptive, non-selected map."""
    seed = SEEDS[0]
    truth = data["3cycle_field_truth"][:, FIELD_KEYS_3C.index((3, 4)), :, 1:, :]
    residuals = {}
    channel_specs = ((0, "SMA temperature", "K"), (1, "HTF temperature", "K"))
    for channel, _, _ in channel_specs:
        residuals[channel] = {}
        for case_index, label in enumerate(data["3cycle_parameter_labels"].tolist()):
            residuals[channel][label] = {}
            for cohort in COHORTS:
                pred = predictions[cohort][seed]["fields"][case_index, FIELD_KEYS_3C.index((3, 4)), channel, 1:, :]
                residuals[channel][label][cohort] = pred - truth[case_index, channel]
    fig, axes = plt.subplots(4, 2, figsize=(10.5, 11), constrained_layout=True, sharex=True, sharey=True)
    rows = []
    for label in PARAMETERS:
        for channel, channel_name, unit in channel_specs:
            rows.append((label, channel, channel_name, unit))
    for row_index, (label, channel, channel_name, unit) in enumerate(rows):
        max_abs = max(float(np.max(np.abs(residuals[channel][label][cohort]))) for cohort in COHORTS)
        max_abs = max(max_abs, 1e-12)
        for col_index, cohort in enumerate(COHORTS):
            axis = axes[row_index, col_index]
            image = axis.imshow(residuals[channel][label][cohort], origin="lower", aspect="auto",
                                extent=(0., 1., 1. / 49., 1.), cmap="coolwarm", vmin=-max_abs, vmax=max_abs,
                                interpolation="nearest")
            axis.set_title(f"{label} · {cohort.replace('_', ' ')} · {channel_name}")
            axis.set_xlabel("Normalized radial coordinate")
            axis.set_ylabel("Normalized time")
            fig.colorbar(image, ax=axis, label=f"Prediction − reference ({unit})", shrink=.88)
    fig.suptitle("Third-cycle Stage-4 HRO error maps · fixed first seed", fontsize=14)
    png = output / "c3s4_error_maps.png"
    svg = output / "c3s4_error_maps.svg"
    fig.savefig(png, dpi=180)
    with matplotlib.rc_context({"svg.hashsalt": "sma-sciml-hro-expansion-c3s4"}):
        fig.savefig(svg, metadata={"Date": None})
    plt.close(fig)
    return {png.name: sha(png), svg.name: sha(svg)}


def repair_figure_metadata(output: Path) -> dict:
    """Regenerate only the deterministic figure and preserve the failed audit."""
    data, _ = _validate_archive()
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    old_figure_hashes = dict(summary["figure_sha256"])
    observed_figure_hashes = {
        name: sha(output / name) for name in old_figure_hashes
    }
    for rel, digest in summary["artifacts"].items():
        if rel == "c3s4_error_maps.svg":
            continue  # preserved initial mismatch is the reason for this repair
        if sha(output / rel) != digest:
            raise ValueError(f"Unexpected non-figure evidence change before repair: {rel}")
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    predictions = {cohort: {} for cohort in COHORTS}
    for cohort in COHORTS:
        for seed in SEEDS:
            with np.load(output / cohort / f"s{seed}" / "holdout_predictions.npz", allow_pickle=False) as stored:
                predictions[cohort][seed] = {
                    "states": stored["state_predictions"].copy(),
                    "fields": stored["field_predictions"].copy(),
                }
    new_figure_hashes = _plot_c3s4_error_maps(predictions, data, output)
    repair_record = {
        "status": "repaired_nondeterministic_svg_metadata",
        "preserved_initial_failure": {
            "failure": "Error-map replay differed from the saved figure",
            "diagnosis": "The PNG digest was identical; the SVG differed only because Matplotlib embedded the current UTC rendering timestamp and nondeterministic element identifiers.",
            "old_expected_hashes": old_figure_hashes,
            "observed_hashes_after_failed_verification": observed_figure_hashes,
        },
        "repair": "SVG output now uses a fixed hash salt and omits Date metadata. Verification renders into an ignored workspace runtime directory and does not modify the saved result bundle.",
        "new_figure_hashes": new_figure_hashes,
        "training_or_solver_repeated": False,
        "original_run_implementation_sha256": protocol["implementation_sha256"]["examples/fit_hro_archived_multicycle_expansion.py"],
        "verification_implementation_sha256": sha(Path(__file__)),
    }
    repair_path = output / "figure_repair.json"
    write_json(repair_path, repair_record)
    summary["figure_sha256"] = new_figure_hashes
    summary["figure_repair_record"] = repair_path.name
    summary["artifacts"]["c3s4_error_maps.png"] = new_figure_hashes["c3s4_error_maps.png"]
    summary["artifacts"]["c3s4_error_maps.svg"] = new_figure_hashes["c3s4_error_maps.svg"]
    summary["artifacts"][repair_path.name] = sha(repair_path)
    write_json(summary_path, summary)
    return {
        "status": repair_record["status"],
        "new_figure_hashes": new_figure_hashes,
        "training_repeated": False,
        "solver_calls": 0,
    }


def _relative_change(reference: list[float], expanded: list[float]) -> dict:
    return {
        "reference_seed_values": reference,
        "expanded_seed_values": expanded,
        "reference_mean": float(np.mean(reference)),
        "expanded_mean": float(np.mean(expanded)),
        "relative_change_of_means": float(np.mean(expanded) / np.mean(reference) - 1.) if np.mean(reference) else 0.,
        "expanded_better_seeds": int(sum(new < old for old, new in zip(reference, expanded))),
        "seed_count": len(reference),
    }


def _comparison(reports: dict[str, dict[int, dict]]) -> dict:
    result = {"state": {}, "field": {}}
    for category in ("state", "field"):
        keys = sorted(set(reports[COHORTS[0]][SEEDS[0]][category]) & set(reports[COHORTS[1]][SEEDS[0]][category]))
        for key in keys:
            metrics = [name for name, value in reports[COHORTS[0]][SEEDS[0]][category][key].items()
                       if name != "case_count" and isinstance(value, (int, float))]
            result[category][key] = {}
            for metric in metrics:
                ref = [float(reports[COHORTS[0]][seed][category][key][metric]) for seed in SEEDS]
                exp = [float(reports[COHORTS[1]][seed][category][key][metric]) for seed in SEEDS]
                result[category][key][metric] = _relative_change(ref, exp)
    return result


def _verify_paired_initializations(fit_records: dict[str, dict[int, dict]]) -> dict:
    """Require identical trainable initialization for each matched cohort seed."""
    checked = []
    for seed in SEEDS:
        reference = fit_records[COHORTS[0]][seed]
        expanded = fit_records[COHORTS[1]][seed]
        if reference["torch_initial_rng_state_sha256"] != expanded["torch_initial_rng_state_sha256"]:
            raise ValueError(f"Matched cohorts used different initial PyTorch RNG states for seed {seed}")
        if reference["initial_trainable_parameter_sha256"] != expanded["initial_trainable_parameter_sha256"]:
            raise ValueError(f"Matched cohorts used different initial HRO weights for seed {seed}")
        checked.append(seed)
    return {
        "verified": True,
        "seeds_checked": checked,
        "checks": ["initial_torch_rng_state_sha256", "initial_trainable_parameter_sha256"],
    }


def _protocol(data: dict[str, np.ndarray], audit: dict, fit_indices: list[int], added_indices: list[int],
              experiment_id: str) -> dict:
    fit_ids = [case_key(str(data["2cycle_case_ids"][i])) for i in fit_indices]
    added_ids = [case_key(str(data["2cycle_case_ids"][i])) for i in added_indices]
    holdout_ids = [case_key(str(value)) for value in data["3cycle_case_ids"].tolist()]
    config = asdict(OperatorConfig())
    return {
        "experiment": experiment_id,
        "protocol_written_before_training": True,
        "public_parameter_labels": list(PARAMETERS),
        "cohorts": {
            COHORTS[0]: {"fit_count": 8, "fit_case_keys": fit_ids, "cases_per_parameter": 4},
            COHORTS[1]: {"fit_count": 10, "fit_case_keys": sorted(fit_ids + added_ids),
                         "added_case_keys": added_ids, "cases_per_parameter": 5},
        },
        "reserved_three_cycle_case_keys": holdout_ids,
        "model": {
            "name": "Hierarchical recurrent state-space operator",
            "architecture": config,
            "continuous_and_group_inputs": "515-state, 9-channel condition vector, stage code; archived categorical context remains a two-entry one-hot input",
            "decoder": "Fourier-coordinate attention decoder with hard initial-field construction",
            "parameter_count": "recorded separately for every fitted checkpoint",
        },
        "training": {
            "seeds": list(SEEDS), "updates_per_fit": UPDATES,
            "torch_initialization": "torch.manual_seed(seed) before each HRO construction; matched eight-case and ten-case fits reuse the same initialization per seed",
            "numpy_batch_sampling": "independent default_rng(seed) per fit",
            "fit_count": len(COHORTS) * len(SEEDS), "total_updates": len(COHORTS) * len(SEEDS) * UPDATES,
            "batch_cases": BATCH_CASES, "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
            "weight_decay": 1e-4, "gradient_clip_norm": 1., "warmup_updates": 20,
            "schedule": "linear warmup then cosine decay to 10% of initial learning rate",
            "loss": "eight-block normalized state MSE + field MSE + 0.01 supervised spatial-gradient MSE",
            "queries": {"time": "zero, endpoint and six seeded interior points", "space_indices": SPACE_INDICES.tolist()},
            "selection": "fixed final update; all six fits complete before any three-cycle holdout score is computed",
            "training_only_scales_and_affine_prior": True,
            "precision": "CPU float64; one PyTorch and BLAS thread",
        },
        "evaluation": {
            "input": "first state, archived controls and requested three-cycle horizon only",
            "cases": 2, "case_groups": {label: 1 for label in PARAMETERS},
            "state_transitions_per_case": 14, "field_samples_per_case": 6,
            "state_dimension": 515, "field_shape": [50, 101],
            "field_time_zero_excluded_from_error": True,
            "primary_endpoints": ["c3s4 SMA field RMSE", "c3s4 HTF field RMSE", "c3s4 state-block RMSE"],
            "all_seeds_reported": True, "no_checkpoint_or_hyperparameter_selection": True,
            "scope": "two previously reserved archived three-cycle cases; one case per Parameter group",
        },
        "data_provenance": {
            "derived_archive_path": SOURCE_DATA.relative_to(ROOT).as_posix(),
            "derived_archive_sha256": sha(SOURCE_DATA),
            "archive_audit_sha256": sha(SOURCE_AUDIT),
            "physics_fingerprint": audit["archived_physics_fingerprint"],
            "pipeline_fingerprint": audit["archived_pipeline_fingerprint"],
            "current_hro_condition_overlap": 0,
            "raw_mat_artifacts_reverified": False,
            "source_request_sidecars_and_field_archive_manifest_verified": True,
        },
        "fresh_solver_calls": 0,
        "implementation_sha256": {
            path: sha(ROOT / path) for path in (
                "examples/fit_hro_archived_multicycle_expansion.py",
                "SciML/models/v12/learning_historical_rollout.py",
                "SciML/models/v13/hierarchical_operator.py",
            )
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }


def run(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Preserve prior run; choose a new output directory: {output}")
    data, audit = _validate_archive()
    fit_indices, added_indices = _fixed_fit_indices(data)
    protocol = _protocol(data, audit, fit_indices, added_indices, output.name)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)

    fit_records = {cohort: {} for cohort in COHORTS}
    models = {cohort: {} for cohort in COHORTS}
    prediction_arrays = {cohort: {} for cohort in COHORTS}
    original_threads = torch.get_num_threads()
    started_all = time.perf_counter()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            # Complete every fit before the first access to reserved test labels.
            for cohort in COHORTS:
                indices = fit_indices if cohort == COHORTS[0] else sorted(fit_indices + added_indices)
                for seed in SEEDS:
                    destination = output / cohort / f"s{seed}"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    fit_records[cohort][seed] = _fit_one(data, indices, seed, destination, sha(SOURCE_DATA))

            paired_initialization = _verify_paired_initializations(fit_records)

            scores = {cohort: {} for cohort in COHORTS}
            for cohort in COHORTS:
                for seed in SEEDS:
                    destination = output / cohort / f"s{seed}"
                    model = HierarchicalStateOperator.load(destination / "model.pt")
                    prediction = _predict(model, data)
                    models[cohort][seed] = model
                    prediction_arrays[cohort][seed] = prediction
                    scores[cohort][seed] = _score(prediction, data)
                    np.savez_compressed(
                        destination / "holdout_predictions.npz",
                        case_keys=np.asarray([case_key(str(x)) for x in data["3cycle_case_ids"]]),
                        state_predictions=prediction["states"],
                        field_predictions=prediction["fields"],
                    )
                    write_json(destination / "evaluation.json", scores[cohort][seed])

            figure_hashes = _plot_c3s4_error_maps(prediction_arrays, data, output)
    finally:
        torch.set_num_threads(original_threads)

    artifacts = {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.rglob("*")) if path.is_file() and path.name != "summary.json"
    }
    for name, digest in figure_hashes.items():
        if artifacts.get(name) != digest:
            raise RuntimeError(f"Figure hash mismatch: {name}")
    result = {
        "status": "completed_archived_multicycle_hro_expansion_comparison",
        "fresh_solver_calls": 0,
        "training_fit_count": len(COHORTS) * len(SEEDS),
        "total_updates": len(COHORTS) * len(SEEDS) * UPDATES,
        "total_training_seconds": float(sum(fit_records[c][s]["training_seconds"] for c in COHORTS for s in SEEDS)),
        "total_elapsed_seconds": time.perf_counter() - started_all,
        "fit_records": fit_records,
        "paired_initialization": paired_initialization,
        "three_cycle_scores": scores,
        "paired_data_expansion_comparison": _comparison(scores),
        "all_fits_completed_before_holdout_evaluation": True,
        "all_saved_checkpoints_reloaded_for_evaluation": True,
        "all_initial_state_and_scaler_buffers_frozen_during_training": True,
        "figure_seed": SEEDS[0],
        "figure_sha256": figure_hashes,
        "model_promotion": "not automatic; report every metric, group and seed",
        "limitations": [
            "Only two three-cycle holdout cases are available, one per Parameter group.",
            "The archive pipeline fingerprint differs from the current HRO corpus despite a matching physics fingerprint and state/field contract.",
            "Raw MAT artifacts referenced by the historic case index were unavailable for independent hash re-verification.",
            "The two categorical condition groups do not establish transfer to an additional parameter group or continuous interpolation.",
            "The audit does not establish physical energy closure, solver accuracy or experimental/FE agreement.",
        ],
        "artifacts": artifacts,
    }
    write_json(output / "summary.json", result)
    return {
        "status": result["status"],
        "total_training_seconds": result["total_training_seconds"],
        "total_elapsed_seconds": result["total_elapsed_seconds"],
        "fresh_solver_calls": 0,
        "c3s4_comparison": result["paired_data_expansion_comparison"]["field"]["c3s4"],
    }


def verify(output: Path) -> dict:
    data, _ = _validate_archive()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if protocol["fresh_solver_calls"] != 0 or summary["fresh_solver_calls"] != 0:
        raise ValueError("Unexpected physical-solver use")
    if len(protocol["reserved_three_cycle_case_keys"]) != 2:
        raise ValueError("Unexpected holdout inventory")
    for rel, digest in summary["artifacts"].items():
        if sha(output / rel) != digest:
            raise ValueError(f"Evidence hash mismatch: {rel}")
    for path in ("SciML/models/v12/learning_historical_rollout.py",
                 "SciML/models/v13/hierarchical_operator.py"):
        if protocol["implementation_sha256"][path] != sha(ROOT / path):
            raise ValueError(f"Training model implementation changed after the recorded run: {path}")
    repair_path = output / "figure_repair.json"
    if repair_path.exists():
        repair = json.loads(repair_path.read_text(encoding="utf-8"))
        if repair["status"] != "repaired_nondeterministic_svg_metadata" or repair["training_or_solver_repeated"]:
            raise ValueError("Figure repair record is invalid")
        if repair["original_run_implementation_sha256"] != protocol["implementation_sha256"]["examples/fit_hro_archived_multicycle_expansion.py"]:
            raise ValueError("Figure repair record does not preserve the original run implementation hash")

    fit_records = {
        cohort: {
            seed: json.loads((output / cohort / f"s{seed}" / "fit.json").read_text(encoding="utf-8"))
            for seed in SEEDS
        }
        for cohort in COHORTS
    }
    paired_initialization = _verify_paired_initializations(fit_records)
    if summary.get("paired_initialization") != paired_initialization:
        raise ValueError("Summary is missing the complete paired-initialization check")

    replay_scores = {cohort: {} for cohort in COHORTS}
    predictions_by_cohort = {cohort: {} for cohort in COHORTS}
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            for cohort in COHORTS:
                for seed in SEEDS:
                    destination = output / cohort / f"s{seed}"
                    model = HierarchicalStateOperator.load(destination / "model.pt")
                    prediction = _predict(model, data)
                    with np.load(destination / "holdout_predictions.npz", allow_pickle=False) as stored:
                        if stored["case_keys"].tolist() != protocol["reserved_three_cycle_case_keys"]:
                            raise ValueError("Saved predictions have different holdout identities")
                        np.testing.assert_array_equal(stored["state_predictions"], prediction["states"])
                        np.testing.assert_array_equal(stored["field_predictions"], prediction["fields"])
                    replay_scores[cohort][seed] = _score(prediction, data)
                    predictions_by_cohort[cohort][seed] = prediction
                    recorded = json.loads((destination / "evaluation.json").read_text(encoding="utf-8"))
                    if recorded != replay_scores[cohort][seed]:
                        raise ValueError(f"Recomputed scores differ for {cohort}, seed {seed}")
            runtime_root = ROOT / ".batch_runtime" / output.name
            runtime_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="figure_verify_", dir=runtime_root) as temp_root:
                figure_hashes = _plot_c3s4_error_maps(predictions_by_cohort, data, Path(temp_root))
    finally:
        torch.set_num_threads(original_threads)
    if figure_hashes != summary["figure_sha256"]:
        raise ValueError("Error-map replay differs from the saved figure")
    serialized_replay_scores = {
        cohort: {str(seed): replay_scores[cohort][seed] for seed in SEEDS}
        for cohort in COHORTS
    }
    if serialized_replay_scores != summary["three_cycle_scores"]:
        raise ValueError("Full three-cycle score replay differs from the saved summary")
    if _comparison(replay_scores) != summary["paired_data_expansion_comparison"]:
        raise ValueError("Paired data-expansion metrics differ on replay")
    return {
        "status": "verified_archived_multicycle_hro_expansion_comparison",
        "checkpoint_replays": len(COHORTS) * len(SEEDS),
        "score_recomputation": "exact",
        "figure_replay": "exact hash match",
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
    }


def invalidate_unbound_torch_seed_run(output: Path) -> dict:
    """Label the preserved first attempt invalid without altering its results."""
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    for rel, digest in summary["artifacts"].items():
        if sha(output / rel) != digest:
            raise ValueError(f"Cannot annotate a changed source artifact: {rel}")
    diagnosis = {
        "status": "invalid_seeded_comparison_preserved_for_diagnosis",
        "invalidity": "The first run recorded NumPy batch-sampling seeds but did not call torch.manual_seed(seed) before constructing each HRO model.",
        "consequence": "The saved models and exact replay scores remain historical evidence, but the run is not a valid three-seed comparison and is excluded from scientific conclusions.",
        "preserved": True,
        "training_or_solver_repeated": False,
        "original_protocol_sha256": sha(output / "protocol.json"),
        "original_run_implementation_sha256": protocol["implementation_sha256"]["examples/fit_hro_archived_multicycle_expansion.py"],
        "diagnostic_implementation_sha256": sha(Path(__file__)),
    }
    path = output / "seed_binding_diagnosis.json"
    write_json(path, diagnosis)
    summary["status"] = "preserved_invalid_seed_binding_run"
    summary["experimental_validity"] = "invalid for a fixed three-seed comparison; use only to diagnose the seed-initialization defect"
    summary["seed_binding_diagnosis"] = path.name
    summary["artifacts"][path.name] = sha(path)
    summary["limitations"].append(diagnosis["invalidity"])
    write_json(summary_path, summary)
    return {"status": diagnosis["status"], "original_artifacts_preserved": True,
            "training_repeated": False, "solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--repair-figure-metadata", action="store_true")
    parser.add_argument("--invalidate-unbound-torch-seed", action="store_true")
    args = parser.parse_args()
    if sum((args.verify_only, args.repair_figure_metadata, args.invalidate_unbound_torch_seed)) > 1:
        parser.error("verification and repair options are mutually exclusive")
    result = (verify(args.output) if args.verify_only else
              repair_figure_metadata(args.output) if args.repair_figure_metadata else
              invalidate_unbound_torch_seed_run(args.output) if args.invalidate_unbound_torch_seed else
              run(args.output))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

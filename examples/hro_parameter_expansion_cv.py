"""Cross-validate and expand the Parameter 1/2 HTF readout on archived cycles.

The ten eligible two-cycle conditions are used in leave-one-condition-out
cross-validation, then all ten fit the final local candidate only if the
pre-registered screen passes. The two three-cycle conditions are a locked,
descriptive post-selection cohort and never select the model. The state
backbone and physical solver are not refitted or rerun.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import hro_parameter_time_gate_head_bank as reference
from .audit_historical_multicycle_expansion import DEFAULT_OUTPUT as AUDIT_ROOT
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator
from SciML.models.v13.parameter_routed_hro import ParameterRoutedHRO


EXPERIMENT = "hro_parameter_expansion_cv_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT
DERIVED_PATH = AUDIT_ROOT / "derived_multicycle_cases.npz"
SEEDS = (20261121, 20261122, 20261123)
GROUPS = ("Parameter 1", "Parameter 2")
BRANCH_NAMES = {"Parameter 1": "parameter_1", "Parameter 2": "parameter_2"}
BASELINE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010"
REFERENCE_ROOT = ROOT / "evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3"
UPDATES = 120
LEARNING_RATE = 3e-4
INVARIANCE_TOLERANCE = 1e-12
SCORE_TOLERANCE = 1e-10
CV_FOLDS_PER_GROUP = 5
CV_PASS_FOLD_COUNT = 4
CV_PASS_SEED_COUNT = 2


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _id_hash(case_id: str) -> str:
    return hashlib.sha256(case_id.encode("utf-8")).hexdigest()


def _load_data() -> tuple[dict[str, torch.Tensor], dict[str, list[str]], dict[str, str]]:
    if sha(DERIVED_PATH) != json.loads((AUDIT_ROOT / "audit.json").read_text(encoding="utf-8"))["derived_data"]["sha256"]:
        raise ValueError("Archived multicycle expansion data changed after its contract audit")
    with np.load(DERIVED_PATH, allow_pickle=False) as archive:
        labels = archive["2cycle_parameter_labels"].astype(str).tolist()
        ids = archive["2cycle_case_ids"].astype(str).tolist()
        field_cycles = archive["2cycle_field_cycle_stage"].astype(int)
        if not np.array_equal(field_cycles, np.asarray([(c, s) for c in (1, 2) for s in (2, 4)])):
            raise ValueError("Unexpected two-cycle field order in the derived cohort")
        by_group = {
            label: [case_id for case_id, condition in zip(ids, labels) if condition == label]
            for label in GROUPS
        }
        if any(len(by_group[label]) != CV_FOLDS_PER_GROUP for label in GROUPS):
            raise ValueError("Expected five independent two-cycle conditions in each Parameter group")
        arrays = {
            "initial": torch.as_tensor(archive["2cycle_initial"], dtype=torch.float64),
            "control": torch.as_tensor(archive["2cycle_control"], dtype=torch.float64),
            "fields": torch.as_tensor(archive["2cycle_field_truth"], dtype=torch.float64),
        }
        three_cycle = {
            "initial": torch.as_tensor(archive["3cycle_initial"], dtype=torch.float64),
            "control": torch.as_tensor(archive["3cycle_control"], dtype=torch.float64),
            "fields": torch.as_tensor(archive["3cycle_field_truth"], dtype=torch.float64),
        }
        three_ids = archive["3cycle_case_ids"].astype(str).tolist()
        three_labels = archive["3cycle_parameter_labels"].astype(str).tolist()
    if not (set(labels) == set(GROUPS) and set(three_labels) == set(GROUPS)):
        raise ValueError("Archived conditions do not cover exactly the two registered Parameter groups")
    if len(three_ids) != 2 or len(set(three_labels)) != 2:
        raise ValueError("The locked three-cycle cohort must contain one case per Parameter group")
    for name, value in arrays.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite archived training data: {name}")
    hashes = {
        "derived_multicycle_cases.npz": sha(DERIVED_PATH),
        "audit.json": sha(AUDIT_ROOT / "audit.json"),
        "parameter_routed_reference_checkpoints": {
            str(seed): sha(REFERENCE_ROOT / f"s{seed}/model.pt") for seed in SEEDS
        },
        "frozen_backbone_checkpoints": {
            str(seed): sha(BASELINE_ROOT / f"s{seed}/model.pt") for seed in SEEDS
        },
    }
    return {"two_cycle": arrays, "three_cycle": three_cycle}, {
        "two_cycle": by_group, "three_cycle": dict(zip(three_labels, three_ids)),
    }, hashes


def _features(labels: list[str]) -> torch.Tensor:
    return torch.tensor([[1.0, 0.0] if label == "Parameter 1" else [0.0, 1.0]
                         for label in labels], dtype=torch.float64)


def _subset(arrays: dict[str, torch.Tensor], ids: list[str], selected: list[str]) -> dict[str, torch.Tensor]:
    lookup = {case_id: index for index, case_id in enumerate(ids)}
    index = [lookup[case_id] for case_id in selected]
    return {name: value[index] for name, value in arrays.items()}


def _predict(model: HierarchicalStateOperator, arrays: dict[str, torch.Tensor], cycles: int,
             labels: list[str] | None = None) -> dict[str, np.ndarray]:
    model.eval()
    material = _features(labels) if labels is not None else None
    with torch.no_grad():
        result = model(
            arrays["initial"], arrays["control"], cycles,
            times=torch.linspace(0.0, 1.0, 50, dtype=torch.float64),
            positions=torch.linspace(0.0, 1.0, 101, dtype=torch.float64),
            material_features=material,
        )
    return {key: result[key].detach().cpu().numpy() for key in ("states", "fields")}


def _fit_adapter(source_path: Path, seed: int, arrays: dict[str, torch.Tensor],
                 fit_ids: list[str], all_fit_ids: list[str], output: Path | None) -> tuple[HierarchicalStateOperator, dict]:
    if output is not None:
        output.mkdir(parents=True)
    model, trainable_names = reference._transfer_with_time_gate(source_path, seed)
    model.eval()
    baseline = HierarchicalStateOperator.load(source_path)
    fit_arrays = _subset(arrays, all_fit_ids, fit_ids)
    source_prediction = _predict(baseline, fit_arrays, 2)
    initial_prediction = _predict(model, fit_arrays, 2)
    initial_delta = max(float(np.max(np.abs(source_prediction[key] - initial_prediction[key])))
                        for key in ("states", "fields"))
    if initial_delta > INVARIANCE_TOLERANCE:
        raise ValueError(f"Zero-initialized time gate does not reproduce its source: {initial_delta:.3e}")

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=1e-4)
    history = []
    started = time.perf_counter()
    model.train()
    for update in range(UPDATES):
        optimizer.zero_grad(set_to_none=True)
        loss = reference._loss(model, fit_arrays, fit_ids)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite HTF readout loss at update {update + 1}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"update": update + 1, "loss": float(loss.detach()),
                        "gradient_norm_before_clip": float(norm)})
    model.eval()
    training_seconds = time.perf_counter() - started
    metadata = {
        "status": "cross_validated_parameter_conditioned_htf_readout",
        "fit_case_count": len(fit_ids),
        "fit_case_id_sha256": sorted(_id_hash(case_id) for case_id in fit_ids),
        "seed": int(seed), "updates": UPDATES, "fresh_solver_calls": 0,
    }
    if output is not None:
        weights = {name: value.detach().cpu() for name, value in model.state_dict().items()
                   if name.startswith("decoder.fluid_time_residual_output.")}
        with (output / "adapter_weights.pt").open("xb") as stream:
            torch.save({"status": "time_gated_htf_residual_only", "weights": weights,
                        "metadata": metadata}, stream)
        _write_json(output / "history.json", history)
        _write_json(output / "fit.json", {
            **metadata, "training_seconds": float(training_seconds),
            "zero_initialized_replay_max_abs": initial_delta,
            "trainable_parameter_names": trainable_names,
            "adapter_sha256": sha(output / "adapter_weights.pt"),
        })
    return model, {"training_seconds": float(training_seconds), "initial_replay_max_abs": initial_delta,
                   "final_loss": history[-1]["loss"], "updates": UPDATES}


def _apply_adapter_state(model: HierarchicalStateOperator, path: Path) -> HierarchicalStateOperator:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    current = model.state_dict()
    keys = set(payload["weights"])
    expected = {key for key in current if key.startswith("decoder.fluid_time_residual_output.")}
    if keys != expected:
        raise ValueError("Saved cross-validation adapter tensor keys do not match this architecture")
    current.update(payload["weights"])
    model.load_state_dict(current, strict=True)
    model.eval()
    return model


def _metric_map(field: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    if field.shape != truth.shape or field.shape != (2, 50, 101):
        raise ValueError(f"Unexpected validation field shape: {field.shape}, {truth.shape}")
    error = field - truth
    t = np.linspace(0.0, 1.0, 50)
    r = np.linspace(0.0, 1.0, 101)
    windows = {
        "entry_htf_K": (t == 0.0, np.ones_like(r, dtype=bool)),
        "early_htf_K": ((t > 0.0) & (t <= 0.20), np.ones_like(r, dtype=bool)),
        "mid_htf_K": ((t > 0.20) & (t <= 0.60), np.ones_like(r, dtype=bool)),
        "late_htf_K": (t >= 0.60, np.ones_like(r, dtype=bool)),
        "future_htf_K": (t > 0.0, np.ones_like(r, dtype=bool)),
        "future_sma_K": (t > 0.0, np.ones_like(r, dtype=bool)),
        "full_future_field_K": (t > 0.0, np.ones_like(r, dtype=bool)),
    }
    result = {}
    for name, (time_mask, radius_mask) in windows.items():
        channel = 0 if name == "future_sma_K" else 1
        if name == "full_future_field_K":
            selected = error[:, time_mask][:, :, radius_mask]
        else:
            selected = error[channel, time_mask][:, radius_mask]
        result[name] = float(np.sqrt(np.mean(np.square(selected))))
    return result


def _fold_validation(reference_model: HierarchicalStateOperator,
                     adapter_model: HierarchicalStateOperator,
                     arrays: dict[str, torch.Tensor], all_ids: list[str],
                     case_id: str, label: str) -> tuple[dict, dict]:
    one = _subset(arrays, all_ids, [case_id])
    reference_output = _predict(reference_model, one, 2, [label])
    adapter_output = _predict(adapter_model, one, 2)
    states_delta = float(np.max(np.abs(reference_output["states"] - adapter_output["states"])))
    if states_delta > INVARIANCE_TOLERANCE:
        raise ValueError(f"HTF readout altered protected states for {label}")
    truth = one["fields"].numpy()
    reference_fields = reference_output["fields"]
    composed_fields = reference_fields.copy()
    # Route only cycle-2 stage-4 HTF from the adapter. The parameter-conditioned
    # SMA and every other field remain those of the joint reference model.
    composed_fields[0, 3, 1] = adapter_output["fields"][0, 3, 1]
    base_fields = reference_fields[0, 3]
    candidate_fields = composed_fields[0, 3]
    base_metrics = _metric_map(base_fields, truth[0, 3])
    candidate_metrics = _metric_map(candidate_fields, truth[0, 3])
    protected = {
        "state_max_abs": states_delta,
        "sma_max_abs": float(np.max(np.abs(composed_fields[:, :, 0] - reference_fields[:, :, 0]))),
        "entry_htf_max_abs": float(np.max(np.abs(candidate_fields[1, 0] - base_fields[1, 0]))),
        "stage2_htf_max_abs": float(np.max(np.abs(composed_fields[:, (0, 2), 1] -
                                                              reference_fields[:, (0, 2), 1]))),
        "first_cycle_stage4_htf_max_abs": float(np.max(np.abs(composed_fields[:, 1, 1] -
                                                                         reference_fields[:, 1, 1]))),
    }
    if max(protected.values()) > INVARIANCE_TOLERANCE:
        raise ValueError(f"A protected output changed in the routed validation composition: {protected}")
    return ({"reference": base_metrics, "candidate": candidate_metrics,
             "case_id_sha256": _id_hash(case_id), "parameter_label": label}, protected)


def _legacy_relative_change_rows(rows: list[dict]) -> dict:
    metrics = ("entry_htf_K", "early_htf_K", "mid_htf_K", "late_htf_K", "future_htf_K",
               "future_sma_K", "full_future_field_K")
    aggregate = {}
    for label in GROUPS:
        group_rows = [row for row in rows if row["parameter_label"] == label]
        aggregate[label] = {"validation_case_count": CV_FOLDS_PER_GROUP, "metrics": {}}
        for metric in metrics:
            reference_values = [row["reference"][metric] for row in group_rows]
            candidate_values = [row["candidate"][metric] for row in group_rows]
            changes = [candidate / baseline - 1.0 if baseline else 0.0
                       for candidate, baseline in zip(candidate_values, reference_values)]
            aggregate[label]["metrics"][metric] = {
                "reference_rmse_mean": float(np.mean(reference_values)),
                "candidate_rmse_mean": float(np.mean(candidate_values)),
                "relative_change_of_pooled_condition_rmse": float(
                    np.sqrt(np.mean(np.square(candidate_values))) /
                    np.sqrt(np.mean(np.square(reference_values))) - 1.0
                ) if any(reference_values) else 0.0,
                "fold_relative_changes": changes,
                "folds_improved": sum(value < 0.0 for value in changes),
            }
    return aggregate


def _relative_change_rows(rows: list[dict]) -> dict:
    """Aggregate held-out condition folds after pooling the three seed fits."""
    aggregate = _legacy_relative_change_rows(rows)
    for label in GROUPS:
        group_rows = [row for row in rows if row["parameter_label"] == label]
        for metric, values in aggregate[label]["metrics"].items():
            fold_changes = []
            for fold in range(1, CV_FOLDS_PER_GROUP + 1):
                fold_rows = [row for row in group_rows if row["fold"] == fold]
                if len(fold_rows) != len(SEEDS):
                    raise ValueError(f"Expected one validation row per seed for {label}, fold {fold}")
                reference = np.asarray([row["reference"][metric] for row in fold_rows], dtype=np.float64)
                candidate = np.asarray([row["candidate"][metric] for row in fold_rows], dtype=np.float64)
                ref_rmse = float(np.sqrt(np.mean(np.square(reference))))
                candidate_rmse = float(np.sqrt(np.mean(np.square(candidate))))
                fold_changes.append(candidate_rmse / ref_rmse - 1.0 if ref_rmse else 0.0)
            values["fold_relative_changes"] = fold_changes
            values["folds_improved"] = sum(value < 0.0 for value in fold_changes)
    return aggregate


def _cv_gate(aggregate: dict) -> dict:
    decisions = {}
    for label in GROUPS:
        metrics = aggregate[label]["metrics"]
        late = metrics["late_htf_K"]
        future = metrics["future_htf_K"]
        group_pass = (
            late["relative_change_of_pooled_condition_rmse"] < 0.0
            and late["folds_improved"] >= CV_PASS_FOLD_COUNT
            and future["relative_change_of_pooled_condition_rmse"] <= 0.0
            and future["folds_improved"] >= CV_PASS_FOLD_COUNT
        )
        decisions[label] = {
            "late_htf_pooled_improved": late["relative_change_of_pooled_condition_rmse"] < 0.0,
            "late_htf_fold_count_pass": late["folds_improved"] >= CV_PASS_FOLD_COUNT,
            "late_htf_folds_improved": late["folds_improved"],
            "future_htf_non_regressive": future["relative_change_of_pooled_condition_rmse"] <= 0.0,
            "future_htf_fold_count_pass": future["folds_improved"] >= CV_PASS_FOLD_COUNT,
            "future_htf_folds_improved": future["folds_improved"],
            "passed": bool(group_pass),
        }
    return {"groups": decisions, "passed": all(row["passed"] for row in decisions.values())}


def _add_seed_stability(gate: dict, rows: list[dict]) -> dict:
    for label in GROUPS:
        for fold in range(1, CV_FOLDS_PER_GROUP + 1):
            by_seed = [row for row in rows if row["parameter_label"] == label and row["fold"] == fold]
            seed_improvements = sum(
                row["candidate"]["late_htf_K"] < row["reference"]["late_htf_K"] for row in by_seed
            )
            gate["groups"][label].setdefault("fold_seed_stability", []).append({
                "fold": fold,
                "seeds_improved": seed_improvements,
                "seed_count_pass": seed_improvements >= CV_PASS_SEED_COUNT,
                "per_seed_improved": [
                    row["candidate"]["late_htf_K"] < row["reference"]["late_htf_K"] for row in by_seed
                ],
            })
        stability = gate["groups"][label]["fold_seed_stability"]
        gate["groups"][label]["seed_stability_pass"] = (
            sum(item["seed_count_pass"] for item in stability) >= CV_PASS_FOLD_COUNT
        )
        gate["groups"][label]["passed"] = bool(
            gate["groups"][label]["passed"] and gate["groups"][label]["seed_stability_pass"]
        )
    gate["passed"] = all(gate["groups"][label]["passed"] for label in GROUPS)
    return gate


def _protocol(ids_by_group: dict, hashes: dict) -> dict:
    audit = json.loads((AUDIT_ROOT / "audit.json").read_text(encoding="utf-8"))
    return {
        "status": "written_before_parameter_expansion_cross_validation",
        "experiment": EXPERIMENT,
        "public_parameter_labels": list(GROUPS),
        "group_definition": "Two categorical condition groups; the underlying physical variables remain continuous model inputs.",
        "objective": "Test whether a frozen stage-4 HTF residual readout transfers to new conditions within each current Parameter group.",
        "data_policy": {
            "existing_archived_data_only": True,
            "fresh_solver_calls": 0,
            "fresh_backbone_training": 0,
            "training_or_selection_on_three_cycle_cases": False,
            "github_push": False,
        },
        "source_data_sha256": hashes,
        "cohort": {
            label: {"condition_hashes": sorted(_id_hash(case_id) for case_id in ids_by_group["two_cycle"][label]),
                    "condition_count": len(ids_by_group["two_cycle"][label])} for label in GROUPS
        },
        "cross_validation": {
            "method": "leave-one-condition-out within each Parameter group",
            "fold_aggregation": "pool seed RMSE values within each held-out condition; count at most one pass per condition fold",
            "folds_per_group": CV_FOLDS_PER_GROUP,
            "fit_conditions_per_fold": 4,
            "validation_conditions_per_fold": 1,
            "seeds": list(SEEDS),
            "updates_per_fit": UPDATES,
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW",
            "weight_decay": 1e-4,
            "gradient_clip_norm": 1.0,
            "adapter": "zero-initialized time-gated HTF residual head; scale 0.25; normalized-time squared gate",
            "trainable_scope": "decoder.fluid_time_residual_output only",
            "target": "cycle-2, stage-4 HTF field",
            "selection_gates": {
                "per_parameter_late_htf_pooled_rmse_improves": True,
                "late_htf_condition_fold_improvement_minimum": CV_PASS_FOLD_COUNT,
                "per_parameter_future_htf_pooled_rmse_non_regressive": True,
                "future_htf_condition_fold_improvement_minimum": CV_PASS_FOLD_COUNT,
                "seeds_improved_per_fold_minimum": CV_PASS_SEED_COUNT,
                "condition_folds_per_parameter": CV_FOLDS_PER_GROUP,
                "state_and_sma_exact_invariance_tolerance": INVARIANCE_TOLERANCE,
                "entry_htf_exact_time_gate_tolerance": INVARIANCE_TOLERANCE,
            },
        },
        "composition_validation": {
            "state_invariance": "compare the joint parameter-conditioned reference state with the time-gated adapter state",
            "sma_invariance": "compare the final routed composition with the joint reference; do not compare the intermediate backbone-only adapter SMA head",
            "modified_output_scope": "cycle-2, stage-4 HTF only",
            "protected_htf_scope": "stage-4 entry, both stage-2 fields, and cycle-1 stage-4 field",
        },
        "locked_three_cycle_replay": {
            "case_hashes_by_parameter": {label: _id_hash(case_id)
                                          for label, case_id in ids_by_group["three_cycle"].items()},
            "one_case_per_parameter": True,
            "used_only_after_cv_gate_and_final_fit": True,
            "selection_or_promotion_use": False,
            "interpretation": "Descriptive post-selection check only; two cases cannot establish independent generalization.",
            "dataset_export_pipeline_differs_from_current_hro": True,
            "raw_mat_source_hash_reverified": audit["source_mat_artifacts_available"] > 0,
        },
        "source_sha256": {name: sha(ROOT / name) for name in (
            "examples/hro_parameter_expansion_cv.py",
            "examples/hro_parameter_time_gate_head_bank.py",
            "SciML/models/v13/hierarchical_operator.py",
            "SciML/models/v13/parameter_routed_hro.py",
        )},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }


def _train_one_saved(source_path: Path, seed: int, arrays: dict[str, torch.Tensor], fit_ids: list[str],
                     all_ids: list[str], output: Path, label: str) -> tuple[HierarchicalStateOperator, dict]:
    model, stats = _fit_adapter(source_path, seed, arrays, fit_ids, all_ids, output)
    metadata = {
        "status": "parameter_expansion_cv_passed_local_candidate",
        "parameter_label": label,
        "fit_condition_hashes": sorted(_id_hash(case_id) for case_id in fit_ids),
        "training_updates": UPDATES,
        "source_backbone_sha256": sha(source_path),
        "derived_data_sha256": sha(DERIVED_PATH),
        "cross_validation_protocol": EXPERIMENT,
        "fresh_solver_calls": 0,
    }
    model.save(output / "model.pt", metadata=metadata)
    return model, {**stats, "model_sha256": sha(output / "model.pt")}


def _three_cycle_replay(arrays: dict[str, torch.Tensor], ids_by_group: dict,
                        final_models: dict[int, dict[str, Path]]) -> dict:
    results = {}
    feature_map = {"Parameter 1": [1.0, 0.0], "Parameter 2": [0.0, 1.0]}
    case_ids = list(ids_by_group["three_cycle"].values())
    ordered_labels = [next(label for label, case_id in ids_by_group["three_cycle"].items() if case_id == value)
                      for value in case_ids]
    if set(ordered_labels) != set(GROUPS):
        raise ValueError("Locked three-cycle cohort is not balanced across Parameter groups")
    # All arrays were saved in group order by the audit pack. Check identities before replay.
    with np.load(DERIVED_PATH, allow_pickle=False) as archive:
        saved_ids = archive["3cycle_case_ids"].astype(str).tolist()
        saved_labels = archive["3cycle_parameter_labels"].astype(str).tolist()
    if case_ids != saved_ids or ordered_labels != saved_labels:
        raise ValueError("Three-cycle array order differs from its locked protocol order")
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    material_features = _features(ordered_labels)
    truth = arrays["three_cycle"]["fields"].numpy()
    for seed, adapters in final_models.items():
        reference_path = REFERENCE_ROOT / f"s{seed}/model.pt"
        routed = ParameterRoutedHRO(
            reference_path, adapters, feature_map, first_routed_cycle=2, target_stage=4,
            invariance_tolerance=INVARIANCE_TOLERANCE,
        )
        reference_model = HierarchicalStateOperator.load(reference_path)
        with torch.no_grad():
            baseline = reference_model(
                arrays["three_cycle"]["initial"], arrays["three_cycle"]["control"], 3,
                times=times, positions=positions, material_features=material_features,
            )
            candidate = routed.predict(
                arrays["three_cycle"]["initial"], arrays["three_cycle"]["control"], 3,
                parameter_labels=ordered_labels, times=times, positions=positions,
            )
        base_state, routed_state = baseline["states"].numpy(), candidate["states"].numpy()
        base_field, routed_field = baseline["fields"].numpy(), candidate["fields"].numpy()
        if baseline["field_keys"] != candidate["field_keys"]:
            raise ValueError("Three-cycle replay field locations differ")
        key_to_index = {key: index for index, key in enumerate(baseline["field_keys"])}
        invariance = {
            "state_max_abs": float(np.max(np.abs(base_state - routed_state))),
            "sma_max_abs": float(np.max(np.abs(base_field[:, :, 0] - routed_field[:, :, 0]))),
            "stage2_htf_max_abs": float(np.max(np.abs(base_field[:, [0, 2, 4], 1] - routed_field[:, [0, 2, 4], 1]))),
            "field_entry_htf_max_abs": float(np.max(np.abs(base_field[:, :, 1, 0] - routed_field[:, :, 1, 0]))),
            "cycle1_stage4_htf_max_abs": float(np.max(np.abs(
                base_field[:, key_to_index[(1, 4)], 1] - routed_field[:, key_to_index[(1, 4)], 1]
            ))),
        }
        if max(invariance.values()) > INVARIANCE_TOLERANCE:
            raise ValueError(f"Three-cycle routed output violated protected fields: {invariance}")
        by_group = {}
        for index, label in enumerate(ordered_labels):
            values = {}
            for cycle in (2, 3):
                slot = key_to_index[(cycle, 4)]
                time_mask = slice(1, None)
                target = truth[index, (cycle - 1) * 2 + 1, :, time_mask, :]
                base_prediction = base_field[index, slot, :, time_mask, :]
                candidate_prediction = routed_field[index, slot, :, time_mask, :]
                for channel, name in enumerate(("sma_K", "htf_K")):
                    base_rmse = float(np.sqrt(np.mean(np.square(base_prediction[channel] - target[channel]))))
                    candidate_rmse = float(np.sqrt(np.mean(np.square(candidate_prediction[channel] - target[channel]))))
                    values.setdefault(f"cycle_{cycle}_stage4_future", {})[name] = {
                        "reference_rmse_K": base_rmse,
                        "candidate_rmse_K": candidate_rmse,
                        "relative_change": candidate_rmse / base_rmse - 1.0 if base_rmse else 0.0,
                    }
            by_group[label] = {
                "case_id_sha256": _id_hash(case_ids[index]),
                "cycles": values,
            }
        results[str(seed)] = {"groups": by_group, "protected_output_max_abs": invariance}
    return results


def _aggregate_three_cycle(rows: dict) -> dict:
    result = {}
    for label in GROUPS:
        result[label] = {}
        for cycle in (2, 3):
            key = f"cycle_{cycle}_stage4_future"
            result[label][key] = {}
            for metric in ("sma_K", "htf_K"):
                baseline = [value["groups"][label]["cycles"][key][metric]["reference_rmse_K"]
                            for value in rows.values()]
                candidate = [value["groups"][label]["cycles"][key][metric]["candidate_rmse_K"]
                             for value in rows.values()]
                result[label][key][metric] = {
                    "reference_seed_mean_K": float(np.mean(baseline)),
                    "candidate_seed_mean_K": float(np.mean(candidate)),
                    "relative_change_of_seed_means": float(np.mean(candidate) / np.mean(baseline) - 1.0),
                    "seeds_improved": int(sum(new < old for old, new in zip(baseline, candidate))),
                    "reference_seed_values_K": baseline,
                    "candidate_seed_values_K": candidate,
                }
    return result


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve prior evidence; choose a fresh output directory")
    data, ids_by_group, hashes = _load_data()
    flat_ids = [case_id for label in GROUPS for case_id in ids_by_group["two_cycle"][label]]
    protocol = _protocol(ids_by_group, hashes)
    output.mkdir(parents=True)
    _write_json(output / "protocol.json", protocol)

    fold_rows = []
    fold_protected = []
    fit_records = []
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for label in GROUPS:
            group_ids = ids_by_group["two_cycle"][label]
            for fold, validation_id in enumerate(group_ids, start=1):
                fit_ids = [case_id for case_id in group_ids if case_id != validation_id]
                for seed in SEEDS:
                    branch = output / "cross_validation" / BRANCH_NAMES[label] / f"fold_{fold:02d}" / f"seed_{seed}"
                    source = BASELINE_ROOT / f"s{seed}/model.pt"
                    model, fit_stats = _fit_adapter(source, seed, data["two_cycle"], fit_ids, flat_ids, branch)
                    reference_model = HierarchicalStateOperator.load(REFERENCE_ROOT / f"s{seed}/model.pt")
                    metrics, protected = _fold_validation(
                        reference_model, model, data["two_cycle"], flat_ids, validation_id, label,
                    )
                    metrics.update({"fold": fold, "seed": seed, "fit_case_count": len(fit_ids),
                                    "fit_case_hashes": sorted(_id_hash(case_id) for case_id in fit_ids),
                                    "training_seconds": fit_stats["training_seconds"]})
                    fold_rows.append(metrics)
                    fold_protected.append({"parameter_label": label, "fold": fold, "seed": seed, **protected})
                    fit_records.append({"parameter_label": label, "fold": fold, "seed": seed,
                                        **fit_stats, "adapter_sha256": sha(branch / "adapter_weights.pt")})
                    _write_json(branch / "validation.json", metrics)

    aggregate = _relative_change_rows(fold_rows)
    gate = _add_seed_stability(_cv_gate(aggregate), fold_rows)

    result = {
        "status": "completed_parameter_expansion_cross_validation",
        "cross_validation_gate": gate,
        "aggregate": aggregate,
        "fold_results": fold_rows,
        "protected_output_checks": fold_protected,
        "fit_records": fit_records,
        "cross_validation_training_seconds": float(sum(row["training_seconds"] for row in fit_records)),
        "fresh_training_branches": len(fit_records),
        "wall_seconds_before_finalization": float(time.perf_counter() - started),
        "fresh_solver_calls": 0,
        "sealed_three_cycle_cases_used_for_selection": False,
        "final_candidate_fitted": False,
        "three_cycle_replay_performed": False,
    }

    final_adapters: dict[int, dict[str, Path]] = {}
    if gate["passed"]:
        final_rows = {}
        for seed in SEEDS:
            final_adapters[seed] = {}
            for label in GROUPS:
                final_dir = output / "final_candidate" / BRANCH_NAMES[label] / f"seed_{seed}"
                model, fit_stats = _train_one_saved(
                    BASELINE_ROOT / f"s{seed}/model.pt", seed, data["two_cycle"],
                    ids_by_group["two_cycle"][label], flat_ids, final_dir, label,
                )
                # Confirm exact round-trip before the candidate is included in the locked replay.
                replay = HierarchicalStateOperator.load(final_dir / "model.pt")
                check_ids = ids_by_group["two_cycle"][label]
                check_arrays = _subset(data["two_cycle"], flat_ids, check_ids)
                before = _predict(model, check_arrays, 2)
                after = _predict(replay, check_arrays, 2)
                replay_delta = max(float(np.max(np.abs(before[key] - after[key]))) for key in before)
                if replay_delta != 0.0:
                    raise ValueError(f"Final adapter checkpoint failed exact replay for {label}: {replay_delta:.3e}")
                final_adapters[seed][label] = final_dir / "model.pt"
                final_rows[f"{seed}:{label}"] = {**fit_stats, "checkpoint_replay_max_abs": replay_delta}
        result["final_candidate_fitted"] = True
        result["final_fit_records"] = final_rows
        result["fresh_training_branches"] += len(final_rows)
        result["three_cycle_replay_performed"] = True
        three_replay = _three_cycle_replay(data, ids_by_group, final_adapters)
        result["three_cycle_replay"] = three_replay
        result["three_cycle_aggregate"] = _aggregate_three_cycle(three_replay)
        result["three_cycle_interpretation"] = (
            "Descriptive post-selection replay only. It was run after the CV gate and final checkpoints were locked; "
            "it was not used for selection, tuning, or promotion. One case per Parameter group is insufficient "
            "to establish independent multicycle generalization."
        )
    else:
        result["three_cycle_interpretation"] = (
            "No three-cycle replay was run because the pre-registered two-cycle cross-validation gate failed. "
            "The two cases remain unopened by this study."
        )
    result["wall_seconds_total"] = float(time.perf_counter() - started)
    result["fresh_training_calls"] = result["fresh_training_branches"]
    result["status"] = "completed_parameter_expansion_cv_with_final_candidate" if gate["passed"] else \
        "completed_parameter_expansion_cv_gate_failed"
    _write_json(output / "summary.json", result)
    return {"status": result["status"], "cross_validation_gate_passed": gate["passed"],
            "final_candidate_fitted": result["final_candidate_fitted"],
            "three_cycle_replay_performed": result["three_cycle_replay_performed"],
            "cross_validation_training_seconds": result["cross_validation_training_seconds"],
            "wall_seconds_total": result["wall_seconds_total"],
            "fresh_training_branches": result["fresh_training_branches"],
            "fresh_solver_calls": 0}


def _verify_adapter_replay(path: Path, source_path: Path, seed: int,
                           arrays: dict[str, torch.Tensor], all_ids: list[str],
                           fit_ids: list[str], adapter_path: Path | None) -> dict[str, float]:
    if adapter_path is None:
        model, _ = reference._transfer_with_time_gate(source_path, seed)
        model = _apply_adapter_state(model, path / "adapter_weights.pt")
    else:
        model = HierarchicalStateOperator.load(adapter_path)
    selected = _subset(arrays, all_ids, fit_ids)
    prediction = _predict(model, selected, 2)
    return {"prediction_max_abs": float(np.max(np.abs(prediction["fields"]))),
            "state_max_abs": float(np.max(np.abs(prediction["states"])))}


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if protocol["experiment"] != EXPERIMENT:
        raise ValueError("Unexpected parameter-expansion protocol")
    data, ids_by_group, hashes = _load_data()
    if protocol["source_data_sha256"] != hashes:
        raise ValueError("Cross-validation source hashes changed")
    if summary["fresh_solver_calls"] != 0 or summary["sealed_three_cycle_cases_used_for_selection"]:
        raise ValueError("Study exceeded the registered data or solver policy")
    flat_ids = [case_id for label in GROUPS for case_id in ids_by_group["two_cycle"][label]]
    fold_rows = []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for label in GROUPS:
            for fold, validation_id in enumerate(ids_by_group["two_cycle"][label], start=1):
                fit_ids = [case_id for case_id in ids_by_group["two_cycle"][label] if case_id != validation_id]
                for seed in SEEDS:
                    branch = output / "cross_validation" / BRANCH_NAMES[label] / f"fold_{fold:02d}" / f"seed_{seed}"
                    if sha(branch / "adapter_weights.pt") != json.loads((branch / "fit.json").read_text())["adapter_sha256"]:
                        raise ValueError("Cross-validation adapter hash mismatch")
                    source = BASELINE_ROOT / f"s{seed}/model.pt"
                    model, _ = reference._transfer_with_time_gate(source, seed)
                    model = _apply_adapter_state(model, branch / "adapter_weights.pt")
                    reference_model = HierarchicalStateOperator.load(REFERENCE_ROOT / f"s{seed}/model.pt")
                    metrics, _ = _fold_validation(reference_model, model, data["two_cycle"], flat_ids,
                                                  validation_id, label)
                    fit_record = json.loads((branch / "fit.json").read_text(encoding="utf-8"))
                    saved = json.loads((branch / "validation.json").read_text(encoding="utf-8"))
                    metrics.update({"fold": fold, "seed": seed, "fit_case_count": len(fit_ids),
                                    "fit_case_hashes": sorted(_id_hash(case_id) for case_id in fit_ids),
                                    # Elapsed training time is audit metadata, not a deterministic
                                    # prediction. Reuse its recorded value when rebuilding summary rows.
                                    "training_seconds": fit_record["training_seconds"]})
                    if (not reference._records_close(saved, metrics, SCORE_TOLERANCE) or
                            fit_record["fit_case_id_sha256"] != sorted(_id_hash(case_id) for case_id in fit_ids) or
                            fit_record["seed"] != seed or fit_record["updates"] != UPDATES or
                            fit_record["adapter_sha256"] != sha(branch / "adapter_weights.pt")):
                        raise ValueError(f"Cross-validation fold replay mismatch: {label}, fold {fold}, seed {seed}")
                    fold_rows.append(metrics)
    if not reference._records_close(fold_rows, summary["fold_results"], SCORE_TOLERANCE):
        raise ValueError("Cross-validation summary does not replay")
    if summary["final_candidate_fitted"]:
        adapter_paths = {}
        for seed in SEEDS:
            adapter_paths[seed] = {}
            for label in GROUPS:
                path = output / "final_candidate" / BRANCH_NAMES[label] / f"seed_{seed}/model.pt"
                model = HierarchicalStateOperator.load(path)
                if not model.config.decoder_fluid_time_residual_head:
                    raise ValueError(f"Final candidate lacks its gated HTF head: {label}")
                adapter_paths[seed][label] = path
        replay = _three_cycle_replay(data, ids_by_group, adapter_paths)
        if not reference._records_close(replay, summary["three_cycle_replay"], SCORE_TOLERANCE):
            raise ValueError("Locked three-cycle replay does not reproduce")
    return {"status": "verified_parameter_expansion_cv_replay",
            "cross_validation_folds_replayed": len(fold_rows),
            "final_candidate_fitted": summary["final_candidate_fitted"],
            "three_cycle_replay_performed": summary["three_cycle_replay_performed"],
            "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

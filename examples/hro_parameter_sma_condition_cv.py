"""Condition-level cross-validation for Parameter 1/2 stage-4 SMA readouts.

This study reuses the ten compatible archived two-cycle conditions.  Each
condition is held out once within its documented Parameter Set; the two
three-cycle cases are never used for fitting, selection, or validation here.
The backbone is frozen and only the selected material expert in the stage-4
SMA decoder is trained.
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

from . import hro_parameter1_stage4_sma_adapter_screen as adapter
from .audit_historical_multicycle_expansion import DEFAULT_OUTPUT as AUDIT_ROOT
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


EXPERIMENT = "hro_parameter_sma_condition_cv_20261201_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT
DERIVED_PATH = AUDIT_ROOT / "derived_multicycle_cases.npz"
GROUPS = ("Parameter 1", "Parameter 2")
GROUP_IDS = {"Parameter 1": "1", "Parameter 2": "2"}
SEEDS = (20261121, 20261122, 20261123)
FOLDS_PER_GROUP = 5
UPDATES = 120
SCALE = 0.10
LEARNING_RATE = 3e-4
DISTILL_WEIGHT = 0.5
LATE_START = 0.60
INVARIANCE_TOLERANCE = 1e-12
SCORE_TOLERANCE = 1e-10
MIN_IMPROVED_FOLDS = 4
MIN_IMPROVED_SEEDS_PER_FOLD = 2


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _id_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _load_data() -> tuple[dict[str, torch.Tensor], dict[str, list[str]], list[str], dict]:
    archive_audit = json.loads((AUDIT_ROOT / "audit.json").read_text(encoding="utf-8"))
    if sha(DERIVED_PATH) != archive_audit["derived_data"]["sha256"]:
        raise ValueError("Archived multicycle data changed after its contract audit")
    with np.load(DERIVED_PATH, allow_pickle=False) as archive:
        ids = archive["2cycle_case_ids"].astype(str).tolist()
        condition_ids = archive["2cycle_condition_ids"].astype(str).tolist()
        labels = archive["2cycle_parameter_labels"].astype(str).tolist()
        field_layout = archive["2cycle_field_cycle_stage"].astype(int)
        if not np.array_equal(field_layout, np.asarray([(cycle, stage) for cycle in (1, 2) for stage in (2, 4)])):
            raise ValueError("Unexpected two-cycle field order")
        if len(ids) != 10 or len(set(ids)) != len(ids) or len(set(condition_ids)) != 10:
            raise ValueError("Expected ten unique two-cycle conditions")
        if set(labels) != set(GROUPS):
            raise ValueError("The archive must contain exactly the two documented Parameter Sets")
        if any(_label_for_id(case_id) != label for case_id, label in zip(ids, labels)):
            raise ValueError("Archived Parameter Set labels disagree with the case-key crosswalk")
        by_group = {group: [case for case, label in zip(ids, labels) if label == group] for group in GROUPS}
        if any(len(by_group[group]) != FOLDS_PER_GROUP for group in GROUPS):
            raise ValueError("Expected five independent conditions in each Parameter Set")
        arrays = {
            "initial": torch.as_tensor(archive["2cycle_initial"], dtype=torch.float64),
            "control": torch.as_tensor(archive["2cycle_control"], dtype=torch.float64),
            "fields": torch.as_tensor(archive["2cycle_field_truth"], dtype=torch.float64),
        }
        if arrays["fields"].shape != (10, 4, 2, 50, 101):
            raise ValueError(f"Unexpected archived field shape: {tuple(arrays['fields'].shape)}")
    if not all(torch.isfinite(value).all() for value in arrays.values()):
        raise ValueError("The archived fit cohort contains nonfinite values")
    hashes = {
        "derived_multicycle_cases.npz": sha(DERIVED_PATH),
        "archive_audit.json": sha(AUDIT_ROOT / "audit.json"),
        "source_checkpoints": {str(seed): sha(adapter._source_path(seed)) for seed in SEEDS},
        "source_candidate": adapter.SOURCE_CANDIDATE,
    }
    return arrays, by_group, ids, {
        "hashes": hashes,
        "condition_ids": dict(zip(ids, condition_ids)),
        "labels": dict(zip(ids, labels)),
        "source_mat_artifacts_available": int(archive_audit["source_mat_artifacts_available"]),
        "archive_export_pipeline_matches_current_hro": False,
    }


def _subset(arrays: dict[str, torch.Tensor], ids: list[str], selected: list[str]) -> dict[str, torch.Tensor]:
    lookup = {case_id: index for index, case_id in enumerate(ids)}
    if any(case_id not in lookup for case_id in selected):
        raise ValueError("A requested condition is absent from the audited archive")
    index = [lookup[case_id] for case_id in selected]
    return {name: value[index] for name, value in arrays.items()}


def _case_metrics(predicted: np.ndarray, truth: np.ndarray, index: int) -> dict[str, float]:
    if predicted.shape != truth.shape or predicted.shape[1:] != (4, 2, 50, 101):
        raise ValueError(f"Unexpected forecast/target shapes: {predicted.shape}, {truth.shape}")
    times = np.linspace(0.0, 1.0, 50)
    future = times > 0.0
    late = times >= LATE_START
    result = {}
    for slot, name in ((1, "c1s4"), (3, "c2s4")):
        for channel, field in ((0, "sma"), (1, "htf")):
            delta = predicted[index, slot, channel] - truth[index, slot, channel]
            result[f"{name}_{field}_future_K"] = float(np.sqrt(np.mean(np.square(delta[future]))))
            if field == "sma":
                result[f"{name}_{field}_late_K"] = float(np.sqrt(np.mean(np.square(delta[late]))))
    delta = predicted[index, 3] - truth[index, 3]
    result["c2s4_full_field_future_K"] = float(np.sqrt(np.mean(np.square(delta[:, future]))))
    return result


def _predict(model: HierarchicalStateOperator, arrays: dict[str, torch.Tensor], ids: list[str]) -> dict[str, np.ndarray]:
    return adapter._prediction(model, arrays, ids)


def _evaluate_pair(model: HierarchicalStateOperator, source_path: Path,
                   arrays: dict[str, torch.Tensor], ids: list[str],
                   heldout_id: str, label: str) -> dict:
    index = ids.index(heldout_id)
    source = HierarchicalStateOperator.load(source_path)
    reference = _predict(source, arrays, ids)
    candidate = _predict(model, arrays, ids)
    base_metrics = _case_metrics(reference["fields"], arrays["fields"].numpy(), index)
    candidate_metrics = _case_metrics(candidate["fields"], arrays["fields"].numpy(), index)
    target_group = np.asarray([_label_for_id(case_id) == label for case_id in ids], dtype=bool)
    other_group = ~target_group
    invariance = {
        "state_max_abs": float(np.max(np.abs(candidate["states"] - reference["states"]))),
        "htf_all_fields_max_abs": float(np.max(np.abs(candidate["fields"][:, :, 1] - reference["fields"][:, :, 1]))),
        "stage2_sma_max_abs": float(np.max(np.abs(candidate["fields"][:, [0, 2], 0] - reference["fields"][:, [0, 2], 0]))),
        "entry_sma_max_abs": float(np.max(np.abs(candidate["fields"][:, [1, 3], 0, 0] - reference["fields"][:, [1, 3], 0, 0]))),
        "other_parameter_set_sma_max_abs": float(np.max(np.abs(
            candidate["fields"][other_group, :, 0] - reference["fields"][other_group, :, 0]
        ))),
    }
    if max(invariance.values()) > INVARIANCE_TOLERANCE:
        raise ValueError(f"Protected output changed for {label}: {invariance}")
    return {"parameter_label": label, "heldout_condition_sha256": _id_hash(heldout_id),
            "reference": base_metrics, "candidate": candidate_metrics, "invariance": invariance}


def _fit_branch(destination: Path, label: str, seed: int, fit_ids: list[str],
                arrays: dict[str, torch.Tensor], all_ids: list[str], hashes: dict) -> dict:
    if destination.exists():
        raise FileExistsError(f"Preserving existing partial evidence: {destination}")
    destination.mkdir(parents=True)
    adapter._configure_target(GROUP_IDS[label])
    adapter.LOSS_PROFILE = "distilled_late"
    source_path = adapter._source_path(seed)
    model, trainable_names = adapter._transfer_with_adapter(source_path, SCALE, seed)
    fit_arrays = _subset(arrays, all_ids, fit_ids)
    source_model = HierarchicalStateOperator.load(source_path)
    times = torch.as_tensor(adapter.BALANCED_TIME_INDICES / 49.0, dtype=torch.float64)
    positions = torch.as_tensor(adapter.POSITION_INDICES / 100.0, dtype=torch.float64)
    with torch.no_grad():
        source_fields = source_model(fit_arrays["initial"], fit_arrays["control"], 2,
                                     times=times, positions=positions)["fields"].detach()
    before = _predict(source_model, fit_arrays, fit_ids)
    zero = _predict(model, fit_arrays, fit_ids)
    zero_delta = max(float(np.max(np.abs(before[key] - zero[key]))) for key in ("states", "fields"))
    if zero_delta > INVARIANCE_TOLERANCE:
        raise ValueError(f"Zero-initialized transfer failed exact source replay: {zero_delta:.3e}")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_names or not trainable:
        raise ValueError("The registered Parameter Set expert has no trainable weights")
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=1e-4)
    history = []
    started = time.perf_counter()
    model.train()
    for update in range(UPDATES):
        optimizer.zero_grad(set_to_none=True)
        loss = adapter._adapter_loss(model, fit_arrays, fit_ids, source_fields)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {update + 1}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"update": update + 1, "loss": float(loss.detach()),
                        "gradient_norm_before_clip": float(norm)})
    elapsed = time.perf_counter() - started
    model.eval()
    expert_index = 0 if label == "Parameter 1" else 1
    prefix = f"decoder.material_solid_stage_expert_residual_outputs.1.{expert_index}."
    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()
               if name.startswith(prefix)}
    if not weights:
        raise ValueError(f"No saved expert tensors found for {label}")
    metadata = {"parameter_label": label, "seed": seed, "updates": UPDATES, "scale": SCALE,
                "fit_condition_hashes": sorted(_id_hash(case_id) for case_id in fit_ids),
                "source_checkpoint_sha256": sha(source_path), "data_sha256": hashes,
                "trainable_parameter_names": trainable_names, "zero_initialized_replay_max_abs": zero_delta,
                "fresh_solver_calls": 0}
    with (destination / "adapter_weights.pt").open("xb") as stream:
        torch.save({"status": "parameter_conditioned_stage4_sma_expert", "weights": weights,
                    "metadata": metadata}, stream)
    with (destination / "training_state.pt").open("xb") as stream:
        torch.save({"optimizer": optimizer.state_dict(), "completed_updates": UPDATES}, stream)
    _write_json(destination / "history.json", history)
    _write_json(destination / "fit.json", {**metadata, "training_seconds": float(elapsed),
                                             "adapter_sha256": sha(destination / "adapter_weights.pt")})
    return {"training_seconds": float(elapsed), "final_loss": history[-1]["loss"],
            "adapter_sha256": sha(destination / "adapter_weights.pt")}


def _apply_saved_adapter(label: str, seed: int, adapter_path: Path) -> HierarchicalStateOperator:
    adapter._configure_target(GROUP_IDS[label])
    adapter.LOSS_PROFILE = "distilled_late"
    model, _ = adapter._transfer_with_adapter(adapter._source_path(seed), SCALE, seed)
    payload = torch.load(adapter_path, map_location="cpu", weights_only=True)
    expert_index = 0 if label == "Parameter 1" else 1
    prefix = f"decoder.material_solid_stage_expert_residual_outputs.1.{expert_index}."
    expected = {name for name in model.state_dict() if name.startswith(prefix)}
    if set(payload["weights"]) != expected:
        raise ValueError(f"Saved expert tensors do not match {label} architecture")
    state = model.state_dict()
    state.update(payload["weights"])
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _fold_aggregate(rows: list[dict]) -> dict:
    metrics = ("c1s4_sma_future_K", "c2s4_sma_late_K", "c2s4_sma_future_K",
               "c2s4_htf_future_K", "c2s4_full_field_future_K")
    aggregate = {}
    for label in GROUPS:
        group_rows = [row for row in rows if row["parameter_label"] == label]
        if len(group_rows) != FOLDS_PER_GROUP * len(SEEDS):
            raise ValueError(f"Wrong CV row count for {label}")
        aggregate[label] = {"condition_count": FOLDS_PER_GROUP, "metrics": {}}
        for metric in metrics:
            ref = np.asarray([row["reference"][metric] for row in group_rows], dtype=np.float64)
            cand = np.asarray([row["candidate"][metric] for row in group_rows], dtype=np.float64)
            fold_changes = []
            fold_seed_counts = []
            for fold in range(1, FOLDS_PER_GROUP + 1):
                fold_rows = [row for row in group_rows if row["fold"] == fold]
                if len(fold_rows) != len(SEEDS):
                    raise ValueError(f"Expected three seeds for {label}, fold {fold}")
                base_values = np.asarray([row["reference"][metric] for row in fold_rows])
                candidate_values = np.asarray([row["candidate"][metric] for row in fold_rows])
                base_rmse = float(np.sqrt(np.mean(np.square(base_values))))
                candidate_rmse = float(np.sqrt(np.mean(np.square(candidate_values))))
                fold_changes.append(candidate_rmse / base_rmse - 1.0 if base_rmse else 0.0)
                fold_seed_counts.append(int(np.sum(candidate_values < base_values)))
            pooled_change = float(np.sqrt(np.mean(cand ** 2)) / np.sqrt(np.mean(ref ** 2)) - 1.0)
            aggregate[label]["metrics"][metric] = {
                "reference_pooled_rmse_K": float(np.sqrt(np.mean(ref ** 2))),
                "candidate_pooled_rmse_K": float(np.sqrt(np.mean(cand ** 2))),
                "pooled_relative_change": pooled_change,
                "fold_relative_changes": fold_changes,
                "folds_improved": int(sum(change < -SCORE_TOLERANCE for change in fold_changes)),
                "folds_non_regressive": int(sum(change <= SCORE_TOLERANCE for change in fold_changes)),
                "fold_seed_improvement_counts": fold_seed_counts,
                "seed_stable_folds": int(sum(count >= MIN_IMPROVED_SEEDS_PER_FOLD for count in fold_seed_counts)),
            }
    return aggregate


def _gates(aggregate: dict, rows: list[dict]) -> dict:
    decisions = {}
    protected = [value for row in rows for value in row["invariance"].values()]
    exact_protected = max(protected, default=0.0) <= INVARIANCE_TOLERANCE
    for label in GROUPS:
        metric_rows = aggregate[label]["metrics"]
        late = metric_rows["c2s4_sma_late_K"]
        future = metric_rows["c2s4_sma_future_K"]
        first_cycle = metric_rows["c1s4_sma_future_K"]
        full_field = metric_rows["c2s4_full_field_future_K"]
        decisions[label] = {
            "late_sma_pooled_improved": late["pooled_relative_change"] < -SCORE_TOLERANCE,
            "late_sma_improved_condition_folds": late["folds_improved"],
            "late_sma_minimum_condition_folds_met": late["folds_improved"] >= MIN_IMPROVED_FOLDS,
            "late_sma_seed_stable_folds": late["seed_stable_folds"],
            "late_sma_seed_stability_met": late["seed_stable_folds"] >= MIN_IMPROVED_FOLDS,
            "c2s4_future_sma_non_regressive": future["pooled_relative_change"] <= SCORE_TOLERANCE
                and future["folds_non_regressive"] >= MIN_IMPROVED_FOLDS,
            "c1s4_future_sma_non_regressive": first_cycle["pooled_relative_change"] <= SCORE_TOLERANCE
                and first_cycle["folds_non_regressive"] >= MIN_IMPROVED_FOLDS,
            "c2s4_full_field_non_regressive": full_field["pooled_relative_change"] <= SCORE_TOLERANCE
                and full_field["folds_non_regressive"] >= MIN_IMPROVED_FOLDS,
            "protected_outputs_exact": exact_protected,
            "passed": bool(
                late["pooled_relative_change"] < -SCORE_TOLERANCE
                and late["folds_improved"] >= MIN_IMPROVED_FOLDS
                and late["seed_stable_folds"] >= MIN_IMPROVED_FOLDS
                and future["pooled_relative_change"] <= SCORE_TOLERANCE
                and future["folds_non_regressive"] >= MIN_IMPROVED_FOLDS
                and first_cycle["pooled_relative_change"] <= SCORE_TOLERANCE
                and first_cycle["folds_non_regressive"] >= MIN_IMPROVED_FOLDS
                and full_field["pooled_relative_change"] <= SCORE_TOLERANCE
                and full_field["folds_non_regressive"] >= MIN_IMPROVED_FOLDS
                and exact_protected
            ),
        }
    return {"groups": decisions, "passed": all(value["passed"] for value in decisions.values()),
            "maximum_protected_output_abs_difference": max(protected, default=0.0)}


def _protocol(output: Path, hashes: dict, by_group: dict, audit: dict) -> dict:
    return {
        "status": "written_before_parameter_sma_condition_cv",
        "experiment": EXPERIMENT,
        "public_labels": ["Material Parameter Set 1", "Material Parameter Set 2"],
        "figure_and_table_labels": list(GROUPS),
        "group_definition": "The two documented categorical Parameter Sets in the compatible archive; geometry and operating controls remain continuous inputs.",
        "objective": "Evaluate stage-4 SMA readout transfer to held-out two-cycle conditions within each documented Parameter Set.",
        "output_directory": str(output),
        "data_policy": {"existing_archive_only": True, "two_cycle_only": True,
                        "three_cycle_cases_used": False, "fresh_solver_calls": 0,
                        "fresh_backbone_training": 0, "github_push": False},
        "data_provenance": {
            "raw_mat_files_available_locally": audit["source_mat_artifacts_available"],
            "archive_export_pipeline_matches_current_hro": audit["archive_export_pipeline_matches_current_hro"],
            "interpretation": "Internal compatibility-conditioned diagnostics; the unavailable raw MAT source and differing export pipeline limit independent provenance claims.",
        },
        "source_data_sha256": hashes,
        "cohort": {label: {"condition_hashes": sorted(_id_hash(case_id) for case_id in by_group[label]),
                           "condition_count": len(by_group[label])} for label in GROUPS},
        "cross_validation": {
            "method": "leave-one-condition-out within each Parameter Set",
            "folds_per_set": FOLDS_PER_GROUP, "fit_conditions_per_fold": FOLDS_PER_GROUP - 1,
            "validation_conditions_per_fold": 1, "seeds": list(SEEDS), "updates_per_fit": UPDATES,
            "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": 1e-4,
            "gradient_clip_norm": 1.0,
            "adapter": "zero-initialized two-expert residual decoder for stage-4 SMA; selected expert only",
            "adapter_scale": SCALE, "loss_profile": "late-stage SMA supervision with source-model distillation before normalized time 0.60",
            "distillation_weight": DISTILL_WEIGHT, "fit_times": adapter.BALANCED_TIME_INDICES.tolist(),
            "fit_positions": adapter.POSITION_INDICES.tolist(),
        },
        "registered_gates": {
            "late_sma_pooled_improvement_per_set": True,
            "late_sma_improved_condition_folds_minimum": MIN_IMPROVED_FOLDS,
            "late_sma_seed_improvements_per_fold_minimum": MIN_IMPROVED_SEEDS_PER_FOLD,
            "late_sma_seed_stable_folds_minimum": MIN_IMPROVED_FOLDS,
            "c2s4_future_sma_and_full_field_non_regressive_in_at_least_four_folds": True,
            "c1s4_future_sma_non_regressive_in_at_least_four_folds": True,
            "state_htf_stage2_sma_entry_and_other_parameter_set_outputs_exact_tolerance": INVARIANCE_TOLERANCE,
            "default_model_promotion": False,
        },
        "claim_boundary": "Two Parameter Sets and ten archived conditions do not support a third set, unseen-parameter interpolation, independent-grid transfer, or independent material generalization.",
        "source_code_sha256": {"examples/hro_parameter_sma_condition_cv.py": sha(Path(__file__)),
                               "examples/hro_parameter1_stage4_sma_adapter_screen.py": sha(ROOT / "examples/hro_parameter1_stage4_sma_adapter_screen.py"),
                               "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py")},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }


def _artifact_hashes(output: Path) -> dict[str, str]:
    return {path.relative_to(output).as_posix(): sha(path) for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"}


def _merge_final_experts(output: Path, seed: int, hashes: dict) -> dict:
    adapter._configure_target("1")
    adapter.LOSS_PROFILE = "distilled_late"
    source_path = adapter._source_path(seed)
    model, _ = adapter._transfer_with_adapter(source_path, SCALE, seed)
    state = model.state_dict()
    for label in GROUPS:
        expert_index = 0 if label == "Parameter 1" else 1
        prefix = f"decoder.material_solid_stage_expert_residual_outputs.1.{expert_index}."
        path = output / "final_candidate" / label.lower().replace(" ", "_") / f"seed_{seed}" / "adapter_weights.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        expected = {name for name in state if name.startswith(prefix)}
        if set(payload["weights"]) != expected:
            raise ValueError(f"Final expert weights do not match {label} for seed {seed}")
        state.update(payload["weights"])
    model.load_state_dict(state, strict=True)
    model.eval()
    destination = output / "final_candidate" / "joint" / f"seed_{seed}"
    destination.mkdir(parents=True)
    model.save(destination / "model.pt", metadata={
        "status": "cross_validated_parameter_conditioned_sma_local_candidate",
        "parameter_labels": list(GROUPS), "seed": seed, "adapter_scale": SCALE,
        "source_checkpoint_sha256": sha(source_path), "data_sha256": hashes,
        "cross_validation_gate_passed": True, "default_model_promoted": False,
        "independent_test_performed": False,
    })
    replay = HierarchicalStateOperator.load(destination / "model.pt")
    if not _records_close(model.state_dict(), replay.state_dict(), 0.0):
        raise ValueError(f"Joint final model did not round-trip exactly for seed {seed}")
    return {"checkpoint": destination.relative_to(output).as_posix() + "/model.pt",
            "checkpoint_sha256": sha(destination / "model.pt"),
            "joint_state_roundtrip_max_abs": 0.0}


def _verify_final_candidates(output: Path, seed_records: dict[int, dict], arrays: dict[str, torch.Tensor],
                             ids: list[str]) -> dict:
    maxima = []
    checkpoint_hashes = {}
    for seed in SEEDS:
        source_path = adapter._source_path(seed)
        final_path = output / seed_records[str(seed)]["checkpoint"]
        saved_model = HierarchicalStateOperator.load(final_path)
        adapter._configure_target("1")
        adapter.LOSS_PROFILE = "distilled_late"
        rebuilt, _ = adapter._transfer_with_adapter(source_path, SCALE, seed)
        state = rebuilt.state_dict()
        for label in GROUPS:
            expert_index = 0 if label == "Parameter 1" else 1
            prefix = f"decoder.material_solid_stage_expert_residual_outputs.1.{expert_index}."
            branch = output / "final_candidate" / label.lower().replace(" ", "_") / f"seed_{seed}" / "adapter_weights.pt"
            payload = torch.load(branch, map_location="cpu", weights_only=True)
            expected = {name for name in state if name.startswith(prefix)}
            if set(payload["weights"]) != expected:
                raise ValueError(f"Final replay tensor mismatch for {label}, seed {seed}")
            state.update(payload["weights"])
        rebuilt.load_state_dict(state, strict=True)
        delta = max(float(torch.max(torch.abs(rebuilt.state_dict()[key] - saved_model.state_dict()[key])))
                    for key in rebuilt.state_dict())
        if delta != 0.0:
            raise ValueError(f"Merged model composition replay mismatch for seed {seed}: {delta:.3e}")
        source_prediction = _predict(HierarchicalStateOperator.load(source_path), arrays, ids)
        candidate_prediction = _predict(saved_model, arrays, ids)
        protected = {
            "state_max_abs": float(np.max(np.abs(candidate_prediction["states"] - source_prediction["states"]))),
            "htf_all_fields_max_abs": float(np.max(np.abs(candidate_prediction["fields"][:, :, 1] - source_prediction["fields"][:, :, 1]))),
            "stage2_sma_max_abs": float(np.max(np.abs(candidate_prediction["fields"][:, [0, 2], 0] - source_prediction["fields"][:, [0, 2], 0]))),
            "entry_sma_max_abs": float(np.max(np.abs(candidate_prediction["fields"][:, [1, 3], 0, 0] - source_prediction["fields"][:, [1, 3], 0, 0]))),
        }
        if max(protected.values()) > INVARIANCE_TOLERANCE:
            raise ValueError(f"Final candidate changed a protected output: {protected}")
        maxima.append(max(protected.values()))
        checkpoint_hashes[str(seed)] = sha(final_path)
    return {"status": "verified_joint_parameter_sma_checkpoints",
            "seeds_verified": len(SEEDS), "checkpoint_hashes": checkpoint_hashes,
            "joint_state_replay_max_abs": 0.0,
            "maximum_protected_output_abs_difference": max(maxima, default=0.0),
            "default_model_promoted": False, "independent_test_performed": False}


def _preflight(output: Path = DEFAULT_OUTPUT) -> dict:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory; preserving {output}")
    arrays, by_group, ids, audit = _load_data()
    if len(by_group["Parameter 1"]) != 5 or len(by_group["Parameter 2"]) != 5:
        raise ValueError("Unexpected Parameter Set condition balance")
    for seed in SEEDS:
        source = adapter._source_path(seed)
        if not source.is_file():
            raise FileNotFoundError(source)
        adapter._configure_target("1")
        model, trainable_names = adapter._transfer_with_adapter(source, SCALE, seed)
        one = _subset(arrays, ids, [by_group["Parameter 1"][0]])
        base = HierarchicalStateOperator.load(source)
        baseline = _predict(base, one, [by_group["Parameter 1"][0]])
        initial = _predict(model, one, [by_group["Parameter 1"][0]])
        delta = max(float(np.max(np.abs(baseline[key] - initial[key]))) for key in ("states", "fields"))
        if delta > INVARIANCE_TOLERANCE or not trainable_names:
            raise ValueError(f"Adapter preflight failed for seed {seed}: max replay delta={delta}")
    return {"status": "passed_parameter_sma_condition_cv_preflight", "conditions": len(ids),
            "conditions_by_parameter_set": {key: len(value) for key, value in by_group.items()},
            "seeds": len(SEEDS), "cross_validation_training_branches": len(ids) * len(SEEDS),
            "maximum_training_branches_if_gate_passes": (len(ids) + len(GROUPS)) * len(SEEDS),
            "updates_per_branch": UPDATES, "estimated_training_minutes": 81,
            "estimated_total_minutes_including_replay": 95,
            "fresh_solver_calls": 0, "three_cycle_cases_opened": False,
            "output_directory_absent": not output.exists(), "source_data_sha256": audit["hashes"]}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory; preserving {output}")
    arrays, by_group, ids, audit = _load_data()
    hashes = audit["hashes"]
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    protocol = _protocol(output, hashes, by_group, audit)
    _write_json(output / "protocol.json", protocol)
    rows = []
    training_records = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for label in GROUPS:
            for fold, heldout_id in enumerate(by_group[label], start=1):
                fit_ids = [case_id for case_id in by_group[label] if case_id != heldout_id]
                for seed in SEEDS:
                    branch = output / "cross_validation" / label.lower().replace(" ", "_") / f"fold_{fold:02d}" / f"seed_{seed}"
                    fit_record = _fit_branch(branch, label, seed, fit_ids, arrays, ids, hashes)
                    model = _apply_saved_adapter(label, seed, branch / "adapter_weights.pt")
                    validation = _evaluate_pair(model, adapter._source_path(seed), arrays, ids, heldout_id, label)
                    validation.update({"fold": fold, "seed": seed,
                                       "fit_condition_hashes": sorted(_id_hash(case_id) for case_id in fit_ids),
                                       "training_seconds": fit_record["training_seconds"]})
                    _write_json(branch / "validation.json", validation)
                    rows.append(validation)
                    training_records.append({"parameter_label": label, "fold": fold, "seed": seed, **fit_record})
    aggregate = _fold_aggregate(rows)
    gates = _gates(aggregate, rows)
    final_candidate = {"fitted": False, "default_model_promoted": False,
                       "independent_test_performed": False, "joint_checkpoints": {}}
    if gates["passed"]:
        for label in GROUPS:
            for seed in SEEDS:
                branch = output / "final_candidate" / label.lower().replace(" ", "_") / f"seed_{seed}"
                fit_record = _fit_branch(branch, label, seed, by_group[label], arrays, ids, hashes)
                final_candidate.setdefault("training_records", []).append(
                    {"parameter_label": label, "seed": seed, **fit_record}
                )
        joint_records = {}
        with threadpool_limits(limits=1):
            for seed in SEEDS:
                joint_records[str(seed)] = _merge_final_experts(output, seed, hashes)
            final_candidate["joint_replay"] = _verify_final_candidates(output, joint_records, arrays, ids)
        final_candidate["fitted"] = True
        final_candidate["joint_checkpoints"] = joint_records
    summary = {
        "status": "completed_parameter_sma_condition_cv",
        "fresh_training_branches": len(training_records) + len(final_candidate.get("training_records", [])),
        "fresh_solver_calls": 0,
        "three_cycle_cases_used": False,
        "default_model_promoted": False,
        "aggregate": aggregate,
        "gates": gates,
        "fold_results": rows,
        "training_records": training_records,
        "cross_validation_training_seconds": float(sum(row["training_seconds"] for row in training_records)),
        "total_training_seconds": float(sum(row["training_seconds"] for row in training_records) +
                                         sum(row["training_seconds"] for row in final_candidate.get("training_records", []))),
        "wall_seconds_before_replay": float(time.perf_counter() - started),
        "final_candidate": final_candidate,
        "candidate_decision": ("fitted unpromoted joint local candidate; no independent test" if final_candidate["fitted"]
                               else "CV gate failed; no all-condition fit; default HRO unchanged"),
        "artifacts": _artifact_hashes(output),
    }
    _write_json(output / "summary.json", summary)
    replay = verify(output)
    summary["replay_verification"] = replay
    summary["wall_seconds_total"] = float(time.perf_counter() - started)
    _write_json(output / "summary.json", summary)
    return {"status": summary["status"], "gates_passed": gates["passed"],
            "decision": summary["candidate_decision"], "fresh_training_branches": len(training_records),
            "training_seconds": summary["total_training_seconds"],
            "wall_seconds_total": summary["wall_seconds_total"], "fresh_solver_calls": 0,
            "replay_verification": replay}


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = output.resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    arrays, by_group, ids, audit = _load_data()
    if protocol["experiment"] != EXPERIMENT or protocol["source_data_sha256"] != audit["hashes"]:
        raise ValueError("Protocol/source provenance mismatch")
    if sha(Path(__file__)) != protocol["source_code_sha256"]["examples/hro_parameter_sma_condition_cv.py"]:
        raise ValueError("Study source code changed since protocol registration")
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    replay_rows = []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for label in GROUPS:
            for fold, heldout_id in enumerate(by_group[label], start=1):
                fit_ids = [case_id for case_id in by_group[label] if case_id != heldout_id]
                for seed in SEEDS:
                    branch = output / "cross_validation" / label.lower().replace(" ", "_") / f"fold_{fold:02d}" / f"seed_{seed}"
                    saved_fit = json.loads((branch / "fit.json").read_text(encoding="utf-8"))
                    if saved_fit["fit_condition_hashes"] != sorted(_id_hash(case_id) for case_id in fit_ids):
                        raise ValueError(f"Fit fold identity mismatch: {label} fold {fold}")
                    model = _apply_saved_adapter(label, seed, branch / "adapter_weights.pt")
                    replay = _evaluate_pair(model, adapter._source_path(seed), arrays, ids, heldout_id, label)
                    replay.update({"fold": fold, "seed": seed,
                                   "fit_condition_hashes": saved_fit["fit_condition_hashes"],
                                   "training_seconds": saved_fit["training_seconds"]})
                    saved = json.loads((branch / "validation.json").read_text(encoding="utf-8"))
                    if not _records_close(saved, replay, SCORE_TOLERANCE):
                        raise ValueError(f"Held-out replay mismatch: {label} fold {fold} seed {seed}")
                    replay_rows.append(replay)
    if not _records_close(replay_rows, summary["fold_results"], SCORE_TOLERANCE):
        raise ValueError("Aggregate fold records do not reproduce from saved adapter heads")
    aggregate = _fold_aggregate(replay_rows)
    gates = _gates(aggregate, replay_rows)
    if not _records_close(aggregate, summary["aggregate"], SCORE_TOLERANCE):
        raise ValueError("Condition-level aggregates do not reproduce")
    if not _records_close(gates, summary["gates"], SCORE_TOLERANCE):
        raise ValueError("Registered gate decision does not reproduce")
    expected_training_branches = len(GROUPS) * FOLDS_PER_GROUP * len(SEEDS)
    if summary["final_candidate"]["fitted"]:
        expected_training_branches += len(GROUPS) * len(SEEDS)
    if summary["fresh_training_branches"] != expected_training_branches:
        raise ValueError("Unexpected number of training branches")
    if summary["fresh_solver_calls"] != 0 or summary["three_cycle_cases_used"]:
        raise ValueError("Study exceeded its registered data/solver policy")
    if summary["final_candidate"]["fitted"]:
        if not gates["passed"]:
            raise ValueError("A final local candidate was fitted after the CV gate failed")
        final_replay = _verify_final_candidates(output, summary["final_candidate"]["joint_checkpoints"], arrays, ids)
        if not _records_close(final_replay, summary["final_candidate"]["joint_replay"], SCORE_TOLERANCE):
            raise ValueError("Final joint local candidate replay does not reproduce")
    elif gates["passed"]:
        raise ValueError("CV passed but the registered all-condition local fit is missing")
    return {"status": "verified_parameter_sma_condition_cv_replay",
            "fold_branches_replayed": len(replay_rows), "conditions_replayed": len(ids),
            "protected_output_max_abs": gates["maximum_protected_output_abs_difference"],
            "gates_passed": gates["passed"], "fresh_solver_calls": 0}


def _records_close(expected: object, actual: object, tolerance: float) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected) == set(actual) and all(_records_close(expected[key], actual[key], tolerance)
                                                    for key in expected)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(_records_close(a, b, tolerance)
                                                    for a, b in zip(expected, actual))
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return bool(np.isclose(float(expected), float(actual), rtol=0.0, atol=tolerance))
    return expected == actual


def _label_for_id(case_id: str) -> str:
    lower = case_id.lower()
    if "_recas_" in lower:
        return "Parameter 2"
    if "_reca_" in lower:
        return "Parameter 1"
    raise ValueError(f"Cannot map archived condition to its documented Parameter Set: {_id_hash(case_id)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only and args.verify_only:
        parser.error("Choose either --preflight-only or --verify-only")
    result = _preflight(args.output) if args.preflight_only else verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Continue HRO field fitting while freezing the recurrent state pathway.

The verified ten-case, 200-update checkpoints are resumed for 50 updates.
Only the coordinate field decoder is trainable. Each batch contains one case
from each Parameter group, and each two-cycle fit case is visited exactly ten
additional times. The same two previously inspected three-cycle cases are used
only for post-hoc diagnosis; this is not independent confirmation or a model
promotion test.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, joint_loss
from examples import fit_hro_archived_multicycle_expansion as base
from examples import fit_hro_archived_multicycle_exposure_match as exposure
from examples import fit_hro_archived_multicycle_stratified_exposure as stratified


ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = exposure.SOURCE_RUN
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_archived_multicycle_decoder_only_20261202_r1"
COHORT = "ten_case_decoder_only_250"
BASE_UPDATES = 200
EXTRA_UPDATES = 50
TOTAL_UPDATES = BASE_UPDATES + EXTRA_UPDATES
CONTINUATION_LR = exposure.CONTINUATION_LR
GATE_TOLERANCE = exposure.GATE_TOLERANCE
ENTRY_ABSOLUTE_TOLERANCE = exposure.ENTRY_ABSOLUTE_TOLERANCE
TRAINABLE_PREFIX = "decoder."


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(value), indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _sha(path: Path) -> str:
    return base.sha(path)


def _parameter_hash(model: HierarchicalStateOperator, *, decoder: bool) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name.startswith(TRAINABLE_PREFIX) != decoder:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _set_trainable_scope(model: HierarchicalStateOperator) -> int:
    trainable_count = 0
    for name, parameter in model.named_parameters():
        trainable = name.startswith(TRAINABLE_PREFIX)
        parameter.requires_grad_(trainable)
        if trainable:
            trainable_count += parameter.numel()
    if trainable_count != 102_018:
        raise ValueError(f"Unexpected field-decoder parameter count: {trainable_count}")
    return trainable_count


def _source_contract(data: dict[str, np.ndarray], audit: dict, output: Path) -> dict:
    return exposure._protocol(data, audit, output)


def _protocol(data: dict[str, np.ndarray], audit: dict, output: Path) -> dict:
    fit_indices, added_indices = base._fixed_fit_indices(data)
    all_fit_indices = sorted(fit_indices + added_indices)
    slots = stratified._group_slots(data, all_fit_indices)
    source = _source_contract(data, audit, output)
    return {
        "schema": "hro_archived_multicycle_decoder_only_continuation_v1",
        "status": "registered_before_continuation_fitting",
        "question": "Can a field-decoder-only continuation improve late SMA fields without moving HRO state trajectories or hard initial fields?",
        "interpretation_scope": "Exploratory post-hoc diagnosis on the same two archived three-cycle cases used in prior HRO analyses; not independent confirmation, parameter-transfer evidence, or a promotion test.",
        "model_scope": {
            "trainable_module": "CoordinateDecoder",
            "trainable_parameter_prefix": TRAINABLE_PREFIX,
            "trainable_parameter_count": 102018,
            "total_model_parameter_count": 3106989,
            "all_state_transition_and_memory_parameters_frozen": True,
            "initial_field_contract": "field output at normalized time zero is constructed from the stage-entry state and is independent of decoder weights",
        },
        "training": {
            "resume_from": "verified ten_case_expanded checkpoints after 200 updates",
            "seeds": list(base.SEEDS),
            "additional_updates_per_seed": EXTRA_UPDATES,
            "total_additional_updates": len(base.SEEDS) * EXTRA_UPDATES,
            "batch_size": base.BATCH_CASES,
            "batch_policy": "exactly one case from each of Parameter 1 and Parameter 2 per update",
            "additional_case_visits": "exactly ten per two-cycle fit case in each continuation",
            "learning_rate": CONTINUATION_LR,
            "learning_rate_policy": "hold the saved 10%-of-initial floor constant; no scheduler restart",
            "optimizer_state_restored": True,
            "numpy_and_torch_rng_restored": True,
            "query_sampler": "reuse the archived time and radial query policy",
            "evaluation_opens_after_all_fits": True,
            "case_labels_used_for_training": "two-cycle cohort only",
            "precision": "CPU float64; one PyTorch and BLAS thread",
            "fresh_solver_calls": 0,
            "official_test_labels_loaded": False,
        },
        "pre_registered_gates": [
            "Parameter 1 and Parameter 2 c3s4 SMA future regression no greater than 5% per seed",
            "Parameter 2 c3s4 late and late-middle-radial SMA improve for all three seeds",
            "Parameter 1 and Parameter 2 c3s4 HTF future regression no greater than 5% per seed",
            "Every c3s4 state block regression no greater than 5% for every group and seed",
            "SMA and HTF c3s4 entry errors do not increase beyond 1e-12 K",
            "all three final checkpoints replay exactly",
        ],
        "no_candidate_promotion": True,
        "source_archive_sha256": audit["derived_data"]["sha256"],
        "source_run": source["source_run"],
        "source_implementation_sha256": source["implementation_sha256"],
        "implementation_sha256": {
            "examples/fit_hro_archived_multicycle_decoder_only.py": _sha(Path(__file__)),
            "examples/fit_hro_archived_multicycle_expansion.py": _sha(ROOT / "examples/fit_hro_archived_multicycle_expansion.py"),
            "examples/fit_hro_archived_multicycle_exposure_match.py": _sha(ROOT / "examples/fit_hro_archived_multicycle_exposure_match.py"),
            "examples/fit_hro_archived_multicycle_stratified_exposure.py": _sha(ROOT / "examples/fit_hro_archived_multicycle_stratified_exposure.py"),
            "SciML/models/v12/learning_historical_rollout.py": _sha(ROOT / "SciML/models/v12/learning_historical_rollout.py"),
            "SciML/models/v13/hierarchical_operator.py": _sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "output_path": output.relative_to(ROOT).as_posix(),
    }


def preflight(output: Path) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Preserve prior evidence; choose a new output directory: {output}")
    data, audit = base._validate_archive()
    fit_indices, added_indices = base._fixed_fit_indices(data)
    all_fit_indices = sorted(fit_indices + added_indices)
    slots = stratified._group_slots(data, all_fit_indices)
    protocol = _protocol(data, audit, output)
    json.dumps(protocol, ensure_ascii=False, sort_keys=True, allow_nan=False)
    grad_scope_check = None
    restored = []
    for seed in base.SEEDS:
        source_dir = SOURCE_RUN / "ten_case_expanded" / f"s{seed}"
        fit = json.loads((source_dir / "fit.json").read_text(encoding="utf-8"))
        state = torch.load(source_dir / "training_state.pt", map_location="cpu", weights_only=True)
        if fit.get("updates") != BASE_UPDATES or state.get("completed_updates") != BASE_UPDATES:
            raise ValueError(f"Source checkpoint is not at {BASE_UPDATES} updates for seed {seed}")
        if state["scheduler"].get("last_epoch") != BASE_UPDATES:
            raise ValueError(f"Source scheduler state is incomplete for seed {seed}")
        if not math.isclose(float(state["optimizer"]["param_groups"][0]["lr"]), CONTINUATION_LR,
                            rel_tol=0.0, abs_tol=1e-15):
            raise ValueError(f"Source optimizer is not at the registered LR floor for seed {seed}")
        model = HierarchicalStateOperator.load(source_dir / "model.pt")
        optimizer = torch.optim.AdamW(model.parameters(), lr=base.LEARNING_RATE, weight_decay=1e-4)
        optimizer.load_state_dict(state["optimizer"])
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(state["numpy_rng_json"])
        prior_torch_rng = torch.get_rng_state()
        torch.set_rng_state(state["torch_rng"].cpu())
        torch_restored = torch.equal(torch.get_rng_state(), state["torch_rng"].cpu())
        torch.set_rng_state(prior_torch_rng)
        parameter_count = _set_trainable_scope(model)
        if not optimizer.state or not torch_restored:
            raise RuntimeError(f"Could not restore optimizer/RNG for seed {seed}")
        restored.append({"seed": seed, "source_updates": int(state["completed_updates"]),
                         "optimizer_restored": True, "torch_rng_restored": torch_restored,
                         "numpy_rng_restored": True, "decoder_trainable_parameters": parameter_count})
        if seed == base.SEEDS[0]:
            arrays = base._training_arrays(data, all_fit_indices)
            chosen = np.asarray([slots[base.PARAMETERS[0]][0], slots[base.PARAMETERS[1]][0]], dtype=np.int64)
            time_indices = np.asarray([0, 8, 16, 24, 32, 40, 48, 49], dtype=np.int64)
            positions = torch.as_tensor(base.SPACE_INDICES / 100.0, dtype=torch.float64)
            times = torch.as_tensor(time_indices / 49.0, dtype=torch.float64)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(arrays["initial"][chosen], arrays["control"][chosen], 2,
                               times=times, positions=positions)
            truth = arrays["fields"][chosen][:, :, :, time_indices][:, :, :, :, base.SPACE_INDICES]
            losses = joint_loss(prediction, arrays["states"][chosen], model.feature_scale,
                                field_truth=truth, field_scale=model.decoder.field_scale,
                                positions=positions)
            losses["total"].backward()
            decoder_gradients = [p.grad for n, p in model.named_parameters() if n.startswith(TRAINABLE_PREFIX)]
            frozen_gradients = [p.grad for n, p in model.named_parameters() if not n.startswith(TRAINABLE_PREFIX)]
            grad_scope_check = {
                "decoder_parameters_with_gradients": sum(gradient is not None for gradient in decoder_gradients),
                "decoder_parameters_with_finite_gradients": sum(
                    gradient is not None and bool(torch.isfinite(gradient).all()) for gradient in decoder_gradients),
                "non_decoder_parameters_with_gradients": sum(gradient is not None for gradient in frozen_gradients),
                "training_batch_field_loss_finite": bool(torch.isfinite(losses["field"]).all()),
            }
            if (grad_scope_check["decoder_parameters_with_gradients"] != len(decoder_gradients) or
                    grad_scope_check["decoder_parameters_with_finite_gradients"] != len(decoder_gradients) or
                    grad_scope_check["non_decoder_parameters_with_gradients"] != 0 or
                    not grad_scope_check["training_batch_field_loss_finite"]):
                raise RuntimeError(f"Decoder-only gradient boundary failed: {grad_scope_check}")
            optimizer.zero_grad(set_to_none=True)
    return {
        "status": "preflight_passed",
        "source_run_exact_replay": True,
        "source_checkpoint_count": 6,
        "fit_case_count_by_parameter": {label: len(items) for label, items in slots.items()},
        "decoder_trainable_parameters": 102018,
        "non_decoder_gradients": 0,
        "gradient_scope_check": grad_scope_check,
        "additional_updates": len(base.SEEDS) * EXTRA_UPDATES,
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
        "output_exists": output.exists(),
        "checkpoints": restored,
    }


def _load_predictions(path: Path, expected_keys: list[str]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        keys = stored["case_keys"].tolist()
        if keys != expected_keys:
            raise ValueError(f"Reserved-case key order changed in {path}")
        return {"states": stored["state_predictions"].copy(), "fields": stored["field_predictions"].copy()}


def _save_predictions(path: Path, keys: list[str], prediction: dict[str, np.ndarray]) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, case_keys=np.asarray(keys),
                            state_predictions=prediction["states"], field_predictions=prediction["fields"])


def _predict(model: HierarchicalStateOperator, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    prior_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            return base._predict(model, data)
    finally:
        torch.set_num_threads(prior_threads)


def run(output: Path) -> dict:
    output = Path(output).resolve()
    preflight_result = preflight(output)
    data, audit = base._validate_archive()
    fit_indices, added_indices = base._fixed_fit_indices(data)
    all_fit_indices = sorted(fit_indices + added_indices)
    slots = stratified._group_slots(data, all_fit_indices)
    protocol = _protocol(data, audit, output)
    _write_json(output / "protocol.json", protocol)
    arrays = base._training_arrays(data, all_fit_indices)
    fit_case_keys = [base.case_key(str(data["2cycle_case_ids"][i])) for i in all_fit_indices]
    case_group = {fit_case_keys[slot]: parameter for parameter, group_slots in slots.items() for slot in group_slots}
    torch_threads = torch.get_num_threads()
    fit_records: dict[str, dict] = {}
    candidate_dirs = {}
    started_all = time.perf_counter()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            for seed in base.SEEDS:
                source_dir = SOURCE_RUN / "ten_case_expanded" / f"s{seed}"
                destination = output / COHORT / f"s{seed}"
                destination.mkdir(parents=True, exist_ok=False)
                source_state_path = source_dir / "training_state.pt"
                state = torch.load(source_state_path, map_location="cpu", weights_only=True)
                model = HierarchicalStateOperator.load(source_dir / "model.pt")
                optimizer = torch.optim.AdamW(model.parameters(), lr=base.LEARNING_RATE, weight_decay=1e-4)
                optimizer.load_state_dict(state["optimizer"])
                for group in optimizer.param_groups:
                    group["lr"] = CONTINUATION_LR
                torch.set_rng_state(state["torch_rng"].cpu())
                rng = np.random.default_rng()
                rng.bit_generator.state = json.loads(state["numpy_rng_json"])
                decoder_parameter_count = _set_trainable_scope(model)
                frozen_hash_before = _parameter_hash(model, decoder=False)
                decoder_hash_before = _parameter_hash(model, decoder=True)

                group_orders = {}
                for parameter, group_slots in slots.items():
                    order = np.tile(np.asarray(group_slots, dtype=np.int64), EXTRA_UPDATES // len(group_slots))
                    rng.shuffle(order)
                    group_orders[parameter] = order
                visits = Counter(key for row in json.loads((source_dir / "history.json").read_text(encoding="utf-8"))
                                 for key in row["fit_case_keys"])
                frozen_buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
                history = []
                model.train()
                fit_started = time.perf_counter()
                for offset in range(EXTRA_UPDATES):
                    chosen = np.sort(np.asarray([group_orders[base.PARAMETERS[0]][offset],
                                                 group_orders[base.PARAMETERS[1]][offset]], dtype=np.int64))
                    selected_keys = [fit_case_keys[int(slot)] for slot in chosen]
                    selected_groups = [case_group[key] for key in selected_keys]
                    if sorted(selected_groups) != sorted(base.PARAMETERS):
                        raise RuntimeError("A batch does not contain one case from each Parameter group")
                    for key in selected_keys:
                        visits[key] += 1
                    time_indices = np.r_[0, np.sort(rng.choice(np.arange(1, 49), 6, replace=False)), 49]
                    positions = torch.as_tensor(base.SPACE_INDICES / 100.0, dtype=torch.float64)
                    times = torch.as_tensor(time_indices / 49.0, dtype=torch.float64)
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(arrays["initial"][chosen], arrays["control"][chosen], 2,
                                       times=times, positions=positions)
                    field_truth = arrays["fields"][chosen][:, :, :, time_indices][:, :, :, :, base.SPACE_INDICES]
                    losses = joint_loss(prediction, arrays["states"][chosen], model.feature_scale,
                                        field_truth=field_truth, field_scale=model.decoder.field_scale,
                                        positions=positions)
                    losses["total"].backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0)
                    history.append({
                        "update": BASE_UPDATES + offset + 1,
                        "fit_case_keys": selected_keys,
                        "parameter_groups": selected_groups,
                        "time_indices": time_indices.tolist(),
                        "spatial_points": int(len(base.SPACE_INDICES)),
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "gradient_norm_before_clip": float(grad_norm),
                        **{name: float(value.detach()) for name, value in losses.items()},
                    })
                    optimizer.step()
                elapsed = time.perf_counter() - fit_started
                frozen_hash_after = _parameter_hash(model, decoder=False)
                decoder_hash_after = _parameter_hash(model, decoder=True)
                if frozen_hash_before != frozen_hash_after:
                    raise RuntimeError(f"Non-decoder parameters changed during continuation for seed {seed}")
                for name, value in model.named_buffers():
                    if not torch.equal(value, frozen_buffers[name]):
                        raise RuntimeError(f"Frozen scale or coordinate buffer changed: {name}")
                model.eval()
                model.save(destination / "model.pt", metadata={
                    "study": output.name, "cohort": COHORT, "seed": seed,
                    "source_checkpoint_sha256": _sha(source_dir / "model.pt"),
                    "updates_total": TOTAL_UPDATES, "continuation_updates": EXTRA_UPDATES,
                    "trainable_scope": TRAINABLE_PREFIX, "trainable_parameter_count": decoder_parameter_count,
                    "sampler": "one_per_parameter_group_and_exactly_ten_extra_visits_per_fit_case",
                })
                with (destination / "training_state.pt").open("xb") as stream:
                    torch.save({
                        "optimizer": optimizer.state_dict(),
                        "source_scheduler_state": state["scheduler"],
                        "torch_rng": torch.get_rng_state(),
                        "numpy_rng_json": json.dumps(rng.bit_generator.state),
                        "completed_updates": TOTAL_UPDATES,
                        "continuation_updates": EXTRA_UPDATES,
                        "continuation_learning_rate": CONTINUATION_LR,
                        "source_training_state_sha256": _sha(source_state_path),
                    }, stream)
                _write_json(destination / "continuation_history.json", history)
                record = {
                    "seed": seed,
                    "source_model_sha256": _sha(source_dir / "model.pt"),
                    "source_training_state_sha256": _sha(source_state_path),
                    "source_non_decoder_parameter_sha256": frozen_hash_before,
                    "final_non_decoder_parameter_sha256": frozen_hash_after,
                    "source_decoder_parameter_sha256": decoder_hash_before,
                    "final_decoder_parameter_sha256": decoder_hash_after,
                    "final_model_sha256": _sha(destination / "model.pt"),
                    "completed_updates": TOTAL_UPDATES,
                    "continuation_updates": EXTRA_UPDATES,
                    "constant_learning_rate": CONTINUATION_LR,
                    "continuation_seconds": elapsed,
                    "trainable_parameter_prefix": TRAINABLE_PREFIX,
                    "trainable_parameter_count": decoder_parameter_count,
                    "non_decoder_parameters_unchanged": frozen_hash_before == frozen_hash_after,
                    "case_visit_count_by_parameter": {
                        parameter: {
                            "total_visits": int(sum(visits[fit_case_keys[slot]] for slot in group_slots)),
                            "mean_visits_per_case": float(np.mean([visits[fit_case_keys[slot]] for slot in group_slots])),
                            "continuation_visits_per_case": [EXTRA_UPDATES // len(group_slots)] * len(group_slots),
                        }
                        for parameter, group_slots in slots.items()
                    },
                    "optimizer_state_restored_and_saved": True,
                    "torch_rng_restored_and_saved": True,
                    "numpy_rng_restored_and_saved": True,
                    "one_case_from_each_parameter_per_batch": True,
                    "frozen_buffers_unchanged": True,
                }
                _write_json(destination / "continuation.json", record)
                fit_records[str(seed)] = record
                candidate_dirs[seed] = destination
    finally:
        torch.set_num_threads(torch_threads)

    expected_keys = [base.case_key(str(x)) for x in data["3cycle_case_ids"]]
    predictions = {"reference_10case_200": {}, "continued_10case_250": {}}
    for seed in base.SEEDS:
        source_dir = SOURCE_RUN / "ten_case_expanded" / f"s{seed}"
        predictions["reference_10case_200"][seed] = exposure._load_predictions(
            source_dir / "holdout_predictions.npz", expected_keys)
        model = HierarchicalStateOperator.load(candidate_dirs[seed] / "model.pt")
        prediction = _predict(model, data)
        predictions["continued_10case_250"][seed] = prediction
        _save_predictions(candidate_dirs[seed] / "holdout_predictions.npz", expected_keys, prediction)

    comparison = exposure._build_comparison(data, predictions)
    artifacts = {
        path.relative_to(output).as_posix(): _sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name not in {"summary.json", "verification.json"}
    }
    summary = {
        "status": "completed_hro_archived_multicycle_decoder_only_continuation",
        "fit_records": fit_records,
        "training_fit_count": len(base.SEEDS),
        "additional_updates": len(base.SEEDS) * EXTRA_UPDATES,
        "fresh_training_seconds": float(sum(record["continuation_seconds"] for record in fit_records.values())),
        "total_elapsed_seconds": float(time.perf_counter() - started_all),
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
        "all_continuations_completed_before_reserved_case_evaluation": True,
        "all_saved_checkpoints_replayed_before_scoring": False,
        "comparison_to_ten_case_200": _json_safe(comparison),
        "comparison_gates_passed": bool(comparison["all_gates_passed"]),
        "decision": "not promoted; diagnostic only on the reused two-case three-cycle cohort",
        "preflight": preflight_result,
        "limitations": [
            "The two three-cycle cases were previously inspected and are not independent confirmation.",
            "Only one reserved case is available in each Parameter group.",
            "The continuation adds 25% more optimizer updates and is not an equal-compute comparison.",
            "Only 102,018 field-decoder parameters are updated; state and memory parameters are fixed.",
            "The study does not establish unseen-parameter transfer, longer-cycle stability, energy closure, solver accuracy, or experimental/FE agreement.",
        ],
        "artifacts": artifacts,
    }
    _write_json(output / "summary.json", summary)
    verification = verify(output, persist=True)
    return {
        "status": summary["status"],
        "training_fit_count": summary["training_fit_count"],
        "additional_updates": summary["additional_updates"],
        "fresh_training_seconds": summary["fresh_training_seconds"],
        "fresh_solver_calls": 0,
        "all_gates_passed": comparison["all_gates_passed"],
        "verification": verification["status"],
        "gates": comparison["gates"],
        "parameter2_late_sma": comparison["by_parameter"]["Parameter 2"]["sma_late_K"],
    }


def verify(output: Path, *, persist: bool = False) -> dict:
    output = Path(output).resolve()
    data, audit = base._validate_archive()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "registered_before_continuation_fitting":
        raise ValueError("Decoder-only protocol was not registered before fitting")
    if protocol["source_archive_sha256"] != audit["derived_data"]["sha256"]:
        raise ValueError("Source archive hash changed")
    for relative, digest in protocol["implementation_sha256"].items():
        if _sha(ROOT / relative) != digest:
            raise ValueError(f"Implementation hash changed after protocol registration: {relative}")
    exposure._verify_source_run()
    for seed_key, digest in protocol["source_run"]["ten_case_checkpoints"].items():
        seed = int(seed_key)
        source_dir = SOURCE_RUN / "ten_case_expanded" / f"s{seed}"
        for filename, hash_key in (("fit.json", "fit_record_sha256"), ("model.pt", "model_sha256"),
                                   ("training_state.pt", "training_state_sha256"), ("history.json", "history_sha256")):
            if _sha(source_dir / filename) != digest[hash_key]:
                raise ValueError(f"Bound source checkpoint changed: seed={seed}, file={filename}")
    for relative, digest in summary["artifacts"].items():
        if _sha(output / relative) != digest:
            raise ValueError(f"Evidence artifact hash mismatch: {relative}")

    expected_keys = [base.case_key(str(x)) for x in data["3cycle_case_ids"]]
    fit_indices, added_indices = base._fixed_fit_indices(data)
    all_fit_indices = sorted(fit_indices + added_indices)
    slots = stratified._group_slots(data, all_fit_indices)
    fit_case_keys = [base.case_key(str(data["2cycle_case_ids"][i])) for i in all_fit_indices]
    case_group = {fit_case_keys[slot]: parameter for parameter, group_slots in slots.items() for slot in group_slots}
    predictions = {"reference_10case_200": {}, "continued_10case_250": {}}
    replay_max = 0.0
    state_exact = True
    entry_exact = True
    for seed in base.SEEDS:
        candidate_dir = output / COHORT / f"s{seed}"
        record = json.loads((candidate_dir / "continuation.json").read_text(encoding="utf-8"))
        history = json.loads((candidate_dir / "continuation_history.json").read_text(encoding="utf-8"))
        if len(history) != EXTRA_UPDATES:
            raise ValueError(f"Unexpected continuation history length for seed {seed}")
        visits = Counter()
        for row in history:
            groups = [case_group[key] for key in row["fit_case_keys"]]
            if sorted(groups) != sorted(base.PARAMETERS):
                raise ValueError(f"Batch does not contain both Parameter groups for seed {seed}")
            for key in row["fit_case_keys"]:
                visits[key] += 1
            if not math.isclose(row["learning_rate"], CONTINUATION_LR, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"Unexpected learning rate for seed {seed}")
        if set(visits) != set(fit_case_keys) or any(visits[key] != 10 for key in fit_case_keys):
            raise ValueError(f"Per-case continuation exposure is not exactly ten for seed {seed}")
        final_state = torch.load(candidate_dir / "training_state.pt", map_location="cpu", weights_only=True)
        if record["completed_updates"] != TOTAL_UPDATES or final_state["completed_updates"] != TOTAL_UPDATES:
            raise ValueError(f"Unexpected final update count for seed {seed}")
        model = HierarchicalStateOperator.load(candidate_dir / "model.pt")
        final_decoder_count = _set_trainable_scope(model)
        final_frozen_hash = _parameter_hash(model, decoder=False)
        final_decoder_hash = _parameter_hash(model, decoder=True)
        source_model = HierarchicalStateOperator.load(SOURCE_RUN / "ten_case_expanded" / f"s{seed}" / "model.pt")
        source_frozen_hash = _parameter_hash(source_model, decoder=False)
        source_decoder_hash = _parameter_hash(source_model, decoder=True)
        if (final_frozen_hash != record["source_non_decoder_parameter_sha256"] or
                final_frozen_hash != source_frozen_hash or
                record["final_non_decoder_parameter_sha256"] != final_frozen_hash):
            raise ValueError(f"A non-decoder parameter changed for seed {seed}")
        if (final_decoder_count != record["trainable_parameter_count"] or
                record["source_decoder_parameter_sha256"] != source_decoder_hash or
                record["final_decoder_parameter_sha256"] != final_decoder_hash or
                final_decoder_hash == source_decoder_hash):
            raise ValueError(f"Unexpected decoder parameter change for seed {seed}")
        replay = _predict(model, data)
        stored = _load_predictions(candidate_dir / "holdout_predictions.npz", expected_keys)
        baseline = exposure._load_predictions(
            SOURCE_RUN / "ten_case_expanded" / f"s{seed}" / "holdout_predictions.npz", expected_keys)
        for name in ("states", "fields"):
            difference = float(np.max(np.abs(replay[name] - stored[name])))
            replay_max = max(replay_max, difference)
            if not np.array_equal(replay[name], stored[name]):
                raise ValueError(f"Checkpoint replay is not exact for seed {seed}: {name}")
        states_match = np.array_equal(replay["states"], baseline["states"])
        fields_at_entry_match = np.array_equal(replay["fields"][..., 0, :], baseline["fields"][..., 0, :])
        state_exact = state_exact and states_match
        entry_exact = entry_exact and fields_at_entry_match
        predictions["continued_10case_250"][seed] = replay
        predictions["reference_10case_200"][seed] = baseline
    if not state_exact or not entry_exact:
        raise ValueError("Decoder-only continuation changed state outputs or hard initial fields")
    comparison = exposure._build_comparison(data, predictions)
    if _json_safe(comparison) != summary["comparison_to_ten_case_200"]:
        raise ValueError("Recomputed comparison differs from the saved summary")
    if bool(comparison["all_gates_passed"]) != summary["comparison_gates_passed"]:
        raise ValueError("Saved gate decision differs from recomputation")
    verification = {
        "status": "verified_hro_archived_multicycle_decoder_only_continuation",
        "protocol_sha256": _sha(output / "protocol.json"),
        "summary_sha256": _sha(output / "summary.json"),
        "all_artifact_hashes_match": True,
        "all_three_checkpoints_replayed_exactly": replay_max == 0.0,
        "maximum_checkpoint_replay_difference": replay_max,
        "state_predictions_unchanged_from_source": state_exact,
        "hard_initial_fields_unchanged_from_source": entry_exact,
        "non_decoder_parameters_unchanged": True,
        "continuation_count": len(base.SEEDS),
        "additional_updates": len(base.SEEDS) * EXTRA_UPDATES,
        "reserved_case_predictions_recomputed": True,
        "strict_gates_recomputed": True,
        "comparison_gates_passed": bool(comparison["all_gates_passed"]),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
        "source_run_verified": True,
    }
    if persist:
        _write_json(output / "verification.json", verification)
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only and args.verify_only:
        parser.error("--preflight-only and --verify-only are mutually exclusive")
    if args.preflight_only:
        result = preflight(args.output)
    elif args.verify_only:
        result = verify(args.output, persist=False)
    else:
        result = run(args.output)
    print(json.dumps(_json_safe(result), ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()

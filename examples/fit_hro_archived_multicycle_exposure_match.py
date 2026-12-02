"""Continue the ten-case HRO fit for 50 low-rate updates to match case exposure.

The original fixed-update comparison gave the eight-case reference about 50
sample visits per case and the ten-case expansion about 40. This follow-up
continues the already-fitted ten-case checkpoints at the recorded learning-rate
floor. It uses no new or physical-solver data and does not select on the
reserved three-cycle cases.
"""

from __future__ import annotations

import argparse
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


ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "evidence/local_studies/hro_archived_multicycle_expansion_20261202_r2"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_archived_multicycle_case_exposure_20261202_r2"
COHORT = "ten_case_exposure_matched"
BASE_UPDATES = 200
EXTRA_UPDATES = 50
TOTAL_UPDATES = BASE_UPDATES + EXTRA_UPDATES
CONTINUATION_LR = base.LEARNING_RATE * 0.1
GATE_TOLERANCE = 0.05
ENTRY_ABSOLUTE_TOLERANCE = 1e-12


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def _sha(path: Path) -> str:
    return base.sha(path)


def _load_predictions(path: Path, expected_keys: list[str]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        case_keys = stored["case_keys"].tolist()
        if case_keys != expected_keys:
            raise ValueError(f"Reserved-case key order changed in {path}")
        states = stored["state_predictions"].copy()
        fields = stored["field_predictions"].copy()
    return {"states": states, "fields": fields}


def _case_key_to_group(data: dict[str, np.ndarray]) -> dict[str, str]:
    return {
        base.case_key(str(case_id)): str(group)
        for case_id, group in zip(data["3cycle_case_ids"], data["3cycle_parameter_labels"])
    }


def _verify_source_run() -> dict:
    result = base.verify(SOURCE_RUN)
    expected = {
        "status": "verified_archived_multicycle_hro_expansion_comparison",
        "checkpoint_replays": 6,
        "score_recomputation": "exact",
        "figure_replay": "exact hash match",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"The archived 8/10-case source run failed exact replay verification: {result}")
    return result


def _c3s4_regional_metrics(prediction: dict[str, np.ndarray], data: dict[str, np.ndarray]) -> dict[str, dict]:
    field_index = base.FIELD_KEYS_3C.index((3, 4))
    truth = data["3cycle_field_truth"][:, field_index]
    pred = prediction["fields"][:, field_index]
    time_norm = np.linspace(0.0, 1.0, pred.shape[-2])
    radius_norm = np.linspace(0.0, 1.0, pred.shape[-1])
    late = time_norm > 0.6
    middle_radius = (radius_norm > (1.0 / 3.0)) & (radius_norm <= (2.0 / 3.0))
    groups = data["3cycle_parameter_labels"].tolist()
    records: dict[str, dict] = {}
    for case_index, group in enumerate(groups):
        delta = pred[case_index] - truth[case_index]
        future_delta = delta[:, 1:, :]
        entry_delta = delta[:, 0, :]
        records[str(group)] = {
            "sma_all_future_K": base._rmse(future_delta[0]),
            "htf_all_future_K": base._rmse(future_delta[1]),
            "sma_late_K": base._rmse(delta[0, late, :]),
            "sma_late_middle_radial_K": base._rmse(delta[0, late, :][:, middle_radius]),
            "htf_late_K": base._rmse(delta[1, late, :]),
            "sma_entry_K": base._rmse(entry_delta[0]),
            "htf_entry_K": base._rmse(entry_delta[1]),
        }
    return records


def _score_by_group(prediction: dict[str, np.ndarray], data: dict[str, np.ndarray]) -> dict[str, dict]:
    score = base._score(prediction, data)
    regional = _c3s4_regional_metrics(prediction, data)
    records: dict[str, dict] = {}
    for case_index, group in enumerate(data["3cycle_parameter_labels"].tolist()):
        key = base.case_key(str(data["3cycle_case_ids"][case_index]))
        records[str(group)] = {
            "field": score["per_case"][key]["field"],
            "state": score["per_case"][key]["state"],
            "c3s4_regional": regional[str(group)],
        }
    return {"overall": score, "by_parameter": records}


def _relative_change(reference: float, candidate: float) -> float:
    if reference == 0.0:
        return 0.0 if candidate == 0.0 else math.inf
    return float(candidate / reference - 1.0)


def _build_comparison(data: dict[str, np.ndarray], predictions: dict[str, dict[int, dict[str, np.ndarray]]]) -> dict:
    groups = _case_key_to_group(data)
    result: dict[str, dict] = {}
    for group in base.PARAMETERS:
        result[group] = {}
        for metric in (
            "sma_all_future_K", "htf_all_future_K", "sma_late_K",
            "sma_late_middle_radial_K", "htf_late_K", "sma_entry_K", "htf_entry_K",
        ):
            result[group][metric] = {
                "reference_10case_200_seed_values": [],
                "continued_10case_250_seed_values": [],
                "relative_change_by_seed": [],
                "continued_better_seeds": 0,
                "seed_count": len(base.SEEDS),
            }
        result[group]["state_c3s4"] = {}
        for block in base.BLOCKS:
            result[group]["state_c3s4"][block] = {
                "reference_10case_200_seed_values": [],
                "continued_10case_250_seed_values": [],
                "relative_change_by_seed": [],
            }

    for seed in base.SEEDS:
        reference = predictions["reference_10case_200"][seed]
        candidate = predictions["continued_10case_250"][seed]
        reference_score = _score_by_group(reference, data)
        candidate_score = _score_by_group(candidate, data)
        for group in base.PARAMETERS:
            ref_metrics = reference_score["by_parameter"][group]["c3s4_regional"]
            new_metrics = candidate_score["by_parameter"][group]["c3s4_regional"]
            for metric in result[group]:
                if metric == "state_c3s4":
                    continue
                item = result[group][metric]
                ref_value = float(ref_metrics[metric])
                new_value = float(new_metrics[metric])
                item["reference_10case_200_seed_values"].append(ref_value)
                item["continued_10case_250_seed_values"].append(new_value)
                item["relative_change_by_seed"].append(_relative_change(ref_value, new_value))
                item["continued_better_seeds"] += int(new_value < ref_value)
            for block in base.BLOCKS:
                item = result[group]["state_c3s4"][block]
                ref_value = float(reference_score["by_parameter"][group]["state"]["c3s4"][block])
                new_value = float(candidate_score["by_parameter"][group]["state"]["c3s4"][block])
                item["reference_10case_200_seed_values"].append(ref_value)
                item["continued_10case_250_seed_values"].append(new_value)
                item["relative_change_by_seed"].append(_relative_change(ref_value, new_value))

    for group in result:
        for metric, item in result[group].items():
            if metric == "state_c3s4":
                continue
            item["reference_mean"] = float(np.mean(item["reference_10case_200_seed_values"]))
            item["continued_mean"] = float(np.mean(item["continued_10case_250_seed_values"]))
            item["relative_change_of_means"] = _relative_change(item["reference_mean"], item["continued_mean"])
        for item in result[group]["state_c3s4"].values():
            item["reference_mean"] = float(np.mean(item["reference_10case_200_seed_values"]))
            item["continued_mean"] = float(np.mean(item["continued_10case_250_seed_values"]))
            item["relative_change_of_means"] = _relative_change(item["reference_mean"], item["continued_mean"])

    # The group dictionary contains one sealed case per group. These gates are
    # fixed before fitting; passing them only advances a local diagnostic.
    p1_sma_guard = max(result["Parameter 1"]["sma_all_future_K"]["relative_change_by_seed"]) <= GATE_TOLERANCE
    p2_sma_guard = max(result["Parameter 2"]["sma_all_future_K"]["relative_change_by_seed"]) <= GATE_TOLERANCE
    p2_late_sma = all(value < 0.0 for value in result["Parameter 2"]["sma_late_K"]["relative_change_by_seed"])
    p2_middle_late_sma = all(value < 0.0 for value in result["Parameter 2"]["sma_late_middle_radial_K"]["relative_change_by_seed"])
    htf_guard = all(
        max(result[group]["htf_all_future_K"]["relative_change_by_seed"]) <= GATE_TOLERANCE
        for group in base.PARAMETERS
    )
    state_changes = [
        change
        for group in base.PARAMETERS
        for item in result[group]["state_c3s4"].values()
        for change in item["relative_change_by_seed"]
    ]
    state_guard = max(state_changes) <= GATE_TOLERANCE
    entry_guard = all(
        all(new <= old + ENTRY_ABSOLUTE_TOLERANCE for old, new in zip(
            result[group][metric]["reference_10case_200_seed_values"],
            result[group][metric]["continued_10case_250_seed_values"],
        ))
        for group in base.PARAMETERS
        for metric in ("sma_entry_K", "htf_entry_K")
    )
    gates = {
        "Parameter 1 c3s4 SMA future regression <= 5% for each seed": p1_sma_guard,
        "Parameter 2 c3s4 SMA future regression <= 5% for each seed": p2_sma_guard,
        "Parameter 2 c3s4 SMA late error improves for all seeds": p2_late_sma,
        "Parameter 2 c3s4 SMA late middle-radial error improves for all seeds": p2_middle_late_sma,
        "Both groups c3s4 HTF future regression <= 5% for each seed": htf_guard,
        "Every c3s4 state block regression <= 5% for every group and seed": state_guard,
        "Both c3s4 entry fields do not regress beyond 1e-12 K": entry_guard,
    }
    return {
        "by_parameter": result,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "decision": "local diagnostic only; never auto-promote from the reused two-case cohort",
        "case_key_to_parameter_group": groups,
    }


def _protocol(data: dict[str, np.ndarray], audit: dict, output: Path) -> dict:
    fit_indices, added_indices = base._fixed_fit_indices(data)
    all_fit_indices = sorted(fit_indices + added_indices)
    baseline_protocol = json.loads((SOURCE_RUN / "protocol.json").read_text(encoding="utf-8"))
    baseline_summary = json.loads((SOURCE_RUN / "summary.json").read_text(encoding="utf-8"))
    baseline_verification = _verify_source_run()
    if baseline_summary.get("fresh_solver_calls") != 0 or baseline_summary.get("training_fit_count") != 6:
        raise ValueError("Unexpected source-run scope")

    previous = {}
    for seed in base.SEEDS:
        fit_path = SOURCE_RUN / "ten_case_expanded" / f"s{seed}" / "fit.json"
        model_path = SOURCE_RUN / "ten_case_expanded" / f"s{seed}" / "model.pt"
        state_path = SOURCE_RUN / "ten_case_expanded" / f"s{seed}" / "training_state.pt"
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        fit = json.loads(fit_path.read_text(encoding="utf-8"))
        if state.get("completed_updates") != BASE_UPDATES or fit.get("updates") != BASE_UPDATES:
            raise ValueError(f"Expected a {BASE_UPDATES}-update source checkpoint for seed {seed}")
        if not math.isclose(float(state["optimizer"]["param_groups"][0]["lr"]), CONTINUATION_LR,
                            rel_tol=0.0, abs_tol=1e-15):
            raise ValueError(f"Source optimizer is not at the registered LR floor for seed {seed}")
        if state["scheduler"].get("last_epoch") != BASE_UPDATES:
            raise ValueError(f"Source scheduler state is incomplete for seed {seed}")
        previous[str(seed)] = {
            "fit_record_sha256": _sha(fit_path),
            "model_sha256": _sha(model_path),
            "training_state_sha256": _sha(state_path),
            "history_sha256": _sha(model_path.parent / "history.json"),
            "updates": BASE_UPDATES,
            "learning_rate_at_pause": float(state["optimizer"]["param_groups"][0]["lr"]),
        }

    return {
        "schema": "hro_archived_multicycle_case_exposure_followup_v1",
        "status": "registered_before_continuation_fitting",
        "protocol_written_before_fitting": True,
        "question": "Does a 50-update continuation of the ten-case fit at its recorded learning-rate floor improve the localized third-cycle SMA error when average case visits approach the eight-case reference?",
        "interpretation_scope": "Post-hoc diagnostic on the same two archived three-cycle cases used by earlier HRO analyses; not independent confirmation, parameter-transfer evidence or a promotion test.",
        "cohorts": {
            "eight_case_reference": {"case_count": 8, "updates": 200, "batch_cases": base.BATCH_CASES,
                                     "expected_mean_case_visits": 50},
            "ten_case_reference": {"case_count": 10, "updates": 200, "batch_cases": base.BATCH_CASES,
                                   "expected_mean_case_visits": 40},
            "continued_ten_case": {"case_count": 10, "updates_total": TOTAL_UPDATES,
                                   "continuation_updates": EXTRA_UPDATES,
                                   "batch_cases": base.BATCH_CASES,
                                   "expected_mean_case_visits": 50},
        },
        "fit_case_keys": [base.case_key(str(data["2cycle_case_ids"][i])) for i in all_fit_indices],
        "cases_per_parameter_group": {
            label: int(np.sum(data["2cycle_parameter_labels"][all_fit_indices] == label))
            for label in base.PARAMETERS
        },
        "reserved_three_cycle_case_keys": [base.case_key(str(x)) for x in data["3cycle_case_ids"]],
        "training": {
            "resume_from": "verified ten_case_expanded checkpoints after 200 updates",
            "seeds": list(base.SEEDS),
            "additional_updates_per_seed": EXTRA_UPDATES,
            "learning_rate": CONTINUATION_LR,
            "learning_rate_policy": "hold the existing 10%-of-initial floor constant for the 50 resumed updates; no scheduler restart",
            "optimizer_state_restored": True,
            "numpy_and_torch_rng_restored": True,
            "same_batch_and_query_sampler": True,
            "case_labels_used_for_training": "two-cycle cohort only",
            "all_continuations_complete_before_reserved_case_evaluation": True,
            "precision": "CPU float64; one PyTorch and BLAS thread",
            "fit_count": len(base.SEEDS),
            "total_additional_updates": len(base.SEEDS) * EXTRA_UPDATES,
        },
        "pre_registered_gates": [
            "Parameter 2 c3s4 late and late-middle-radial SMA improve for all three seeds",
            "Parameter 1 and Parameter 2 c3s4 SMA future regression no greater than 5% per seed",
            "Parameter 1 and Parameter 2 c3s4 HTF future regression no greater than 5% per seed",
            "Every c3s4 state-block regression no greater than 5% per group and seed",
            "SMA and HTF c3s4 entry errors do not increase beyond 1e-12 K",
            "all three final checkpoints replay exactly",
        ],
        "no_candidate_promotion": True,
        "fresh_solver_calls": 0,
        "source_archive_sha256": audit["derived_data"]["sha256"],
        "source_run": {
            "path": SOURCE_RUN.relative_to(ROOT).as_posix(),
            "protocol_sha256": _sha(SOURCE_RUN / "protocol.json"),
            "summary_sha256": _sha(SOURCE_RUN / "summary.json"),
            "verification_sha256": _sha(SOURCE_RUN / "verification.json"),
            "ten_case_checkpoints": previous,
        },
        "implementation_sha256": {
            "examples/fit_hro_archived_multicycle_exposure_match.py": _sha(Path(__file__)),
            "examples/fit_hro_archived_multicycle_expansion.py": _sha(ROOT / "examples/fit_hro_archived_multicycle_expansion.py"),
            "SciML/models/v12/learning_historical_rollout.py": _sha(ROOT / "SciML/models/v12/learning_historical_rollout.py"),
            "SciML/models/v13/hierarchical_operator.py": _sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__},
    }


def run(output: Path) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Preserve prior evidence; choose a new output directory: {output}")
    data, audit = base._validate_archive()
    fit_indices, added_indices = base._fixed_fit_indices(data)
    all_fit_indices = sorted(fit_indices + added_indices)
    protocol = _protocol(data, audit, output)
    _write_json(output / "protocol.json", protocol)

    torch_threads = torch.get_num_threads()
    fit_records: dict[str, dict] = {}
    started = time.perf_counter()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            arrays = base._training_arrays(data, all_fit_indices)
            for seed in base.SEEDS:
                source_dir = SOURCE_RUN / "ten_case_expanded" / f"s{seed}"
                destination = output / COHORT / f"s{seed}"
                destination.mkdir(parents=True, exist_ok=False)
                source_model_hash = _sha(source_dir / "model.pt")
                source_state_path = source_dir / "training_state.pt"
                state = torch.load(source_state_path, map_location="cpu", weights_only=True)
                model = HierarchicalStateOperator.load(source_dir / "model.pt")
                if state["completed_updates"] != BASE_UPDATES:
                    raise ValueError(f"Seed {seed} checkpoint update count changed")
                if not math.isclose(float(state["optimizer"]["param_groups"][0]["lr"]), CONTINUATION_LR,
                                    rel_tol=0.0, abs_tol=1e-15):
                    raise ValueError(f"Seed {seed} optimizer is not at the registered LR floor")

                optimizer = torch.optim.AdamW(model.parameters(), lr=base.LEARNING_RATE, weight_decay=1e-4)
                optimizer.load_state_dict(state["optimizer"])
                for group in optimizer.param_groups:
                    group["lr"] = CONTINUATION_LR
                torch.set_rng_state(state["torch_rng"].cpu())
                rng = np.random.default_rng()
                rng.bit_generator.state = json.loads(state["numpy_rng_json"])

                frozen_buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
                before_weights_hash = base._trainable_parameter_sha256(model)
                fit_case_keys = [base.case_key(str(data["2cycle_case_ids"][i])) for i in all_fit_indices]
                history = []
                visit_counts = {key: 0 for key in fit_case_keys}
                original_history = json.loads((source_dir / "history.json").read_text(encoding="utf-8"))
                for record in original_history:
                    for key in record["fit_case_keys"]:
                        visit_counts[key] += 1

                model.train()
                fit_started = time.perf_counter()
                for offset in range(EXTRA_UPDATES):
                    step = BASE_UPDATES + offset
                    chosen = np.sort(rng.choice(len(all_fit_indices), size=base.BATCH_CASES, replace=False))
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
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    chosen_keys = [fit_case_keys[int(i)] for i in chosen]
                    for key in chosen_keys:
                        visit_counts[key] += 1
                    history.append({
                        "update": step + 1,
                        "fit_case_keys": chosen_keys,
                        "time_indices": time_indices.tolist(),
                        "spatial_points": len(base.SPACE_INDICES),
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "gradient_norm_before_clip": float(gradient_norm),
                        **{name: float(value.detach()) for name, value in losses.items()},
                    })
                    optimizer.step()

                elapsed = time.perf_counter() - fit_started
                for name, value in model.named_buffers():
                    if not torch.equal(value, frozen_buffers[name]):
                        raise RuntimeError(f"Frozen scale or coordinate buffer changed during continuation: {name}")
                model.eval()
                model.save(destination / "model.pt", metadata={
                    "study": output.name,
                    "cohort": COHORT,
                    "seed": seed,
                    "fit_case_keys": fit_case_keys,
                    "source_data_sha256": protocol["source_archive_sha256"],
                    "source_checkpoint_sha256": source_model_hash,
                    "updates_total": TOTAL_UPDATES,
                    "continuation_updates": EXTRA_UPDATES,
                    "continuation_learning_rate": CONTINUATION_LR,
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
                group_by_key = {
                    base.case_key(str(data["2cycle_case_ids"][i])): str(data["2cycle_parameter_labels"][i])
                    for i in all_fit_indices
                }
                group_visits = {
                    group: [visit_counts[key] for key in fit_case_keys if group_by_key[key] == group]
                    for group in base.PARAMETERS
                }
                record = {
                    "seed": seed,
                    "source_model_sha256": source_model_hash,
                    "source_training_state_sha256": _sha(source_state_path),
                    "source_trainable_parameter_sha256": before_weights_hash,
                    "final_model_sha256": _sha(destination / "model.pt"),
                    "fit_case_count": len(all_fit_indices),
                    "fit_case_keys": fit_case_keys,
                    "completed_updates": TOTAL_UPDATES,
                    "continuation_updates": EXTRA_UPDATES,
                    "constant_learning_rate": CONTINUATION_LR,
                    "continuation_seconds": elapsed,
                    "case_visits_total": int(sum(visit_counts.values())),
                    "case_visit_count_by_parameter": {
                        group: {"visits_per_case": values, "mean": float(np.mean(values)),
                                "minimum": int(min(values)), "maximum": int(max(values))}
                        for group, values in group_visits.items()
                    },
                    "continuation_history_sha256": _sha(destination / "continuation_history.json"),
                    "optimizer_state_saved": True,
                    "torch_rng_restored_and_saved": True,
                    "numpy_rng_restored_and_saved": True,
                    "frozen_buffers_unchanged": True,
                }
                _write_json(destination / "continuation.json", record)
                fit_records[str(seed)] = record
    finally:
        torch.set_num_threads(torch_threads)

    # No reserved three-cycle target is scored until all three continuations finish.
    expected_keys = protocol["reserved_three_cycle_case_keys"]
    predictions: dict[str, dict[int, dict[str, np.ndarray]]] = {
        "reference_8case_200": {}, "reference_10case_200": {}, "continued_10case_250": {},
    }
    evaluations: dict[str, dict[int, dict]] = {name: {} for name in predictions}
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            for seed in base.SEEDS:
                for name, source in (
                    ("reference_8case_200", SOURCE_RUN / "eight_case_reference" / f"s{seed}"),
                    ("reference_10case_200", SOURCE_RUN / "ten_case_expanded" / f"s{seed}"),
                ):
                    prediction = _load_predictions(source / "holdout_predictions.npz", expected_keys)
                    predictions[name][seed] = prediction
                    evaluations[name][seed] = _score_by_group(prediction, data)

                candidate_dir = output / COHORT / f"s{seed}"
                model = HierarchicalStateOperator.load(candidate_dir / "model.pt")
                prediction = base._predict(model, data)
                predictions["continued_10case_250"][seed] = prediction
                evaluations["continued_10case_250"][seed] = _score_by_group(prediction, data)
                np.savez_compressed(
                    candidate_dir / "holdout_predictions.npz",
                    case_keys=np.asarray(expected_keys, dtype=str),
                    state_predictions=prediction["states"],
                    field_predictions=prediction["fields"],
                )
                _write_json(candidate_dir / "evaluation.json", evaluations["continued_10case_250"][seed])
    finally:
        torch.set_num_threads(torch_threads)

    comparison = _build_comparison(data, predictions)
    artifacts = {
        path.relative_to(output).as_posix(): _sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name not in {"summary.json", "verification.json"}
    }
    summary = {
        "status": "completed_hro_archived_multicycle_case_exposure_followup",
        "training_fit_count": len(base.SEEDS),
        "additional_updates": len(base.SEEDS) * EXTRA_UPDATES,
        "fresh_training_seconds": float(sum(record["continuation_seconds"] for record in fit_records.values())),
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
        "all_continuations_completed_before_reserved_case_evaluation": True,
        "all_saved_checkpoints_replayed_before_scoring": True,
        "fit_records": fit_records,
        "predictions": {
            name: {
                str(seed): {
                    "state_shape": list(predictions[name][seed]["states"].shape),
                    "field_shape": list(predictions[name][seed]["fields"].shape),
                    "by_parameter": evaluations[name][seed]["by_parameter"],
                }
                for seed in base.SEEDS
            }
            for name in predictions
        },
        "comparison_to_ten_case_200": comparison,
        "prior_eight_to_ten_case_result": {
            "c3s4": json.loads((SOURCE_RUN / "summary.json").read_text(encoding="utf-8"))[
                "paired_data_expansion_comparison"]["field"]["c3s4"]
        },
        "model_decision": "not automatically promoted; the two archived three-cycle cases are reused post-hoc diagnostics",
        "limitations": [
            "The two three-cycle cases were previously inspected in earlier HRO analyses and are not independent confirmation.",
            "Only one reserved case is available in each Parameter group.",
            "The continuation adds 25% more optimizer updates; it is not an equal-compute comparison.",
            "Holding the learning-rate floor constant isolates a low-rate continuation, not a new full cosine schedule.",
            "The study does not establish unseen-parameter transfer, longer-cycle accuracy, physical restart semantics, energy closure, or solver/experimental agreement.",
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
        "c3s4_by_parameter": comparison["by_parameter"],
    }


def verify(output: Path, *, persist: bool = False) -> dict:
    output = Path(output).resolve()
    data, audit = base._validate_archive()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if protocol["schema"] != "hro_archived_multicycle_case_exposure_followup_v1":
        raise ValueError("Unexpected follow-up protocol schema")
    if protocol["source_archive_sha256"] != audit["derived_data"]["sha256"]:
        raise ValueError("Derived multicycle archive hash changed")
    for rel, digest in protocol["implementation_sha256"].items():
        if _sha(ROOT / rel) != digest:
            raise ValueError(f"Implementation hash changed: {rel}")
    if _sha(Path(__file__)) != protocol["implementation_sha256"]["examples/fit_hro_archived_multicycle_exposure_match.py"]:
        raise ValueError("Exposure-followup runner changed after the protocol was registered")
    source_verification = _verify_source_run()
    for rel, digest in protocol["source_run"]["ten_case_checkpoints"].items():
        seed = int(rel)
        source_dir = SOURCE_RUN / "ten_case_expanded" / f"s{seed}"
        for filename, hash_key in (("fit.json", "fit_record_sha256"), ("model.pt", "model_sha256"),
                                   ("training_state.pt", "training_state_sha256"), ("history.json", "history_sha256")):
            if _sha(source_dir / filename) != digest[hash_key]:
                raise ValueError(f"Bound source checkpoint changed: seed={seed}, file={filename}")
    for rel, digest in summary["artifacts"].items():
        if _sha(output / rel) != digest:
            raise ValueError(f"Evidence artifact hash mismatch: {rel}")

    fit_indices, added_indices = base._fixed_fit_indices(data)
    all_fit_indices = sorted(fit_indices + added_indices)
    expected_fit_keys = [base.case_key(str(data["2cycle_case_ids"][i])) for i in all_fit_indices]
    if protocol["fit_case_keys"] != expected_fit_keys:
        raise ValueError("Training case set changed")
    expected_holdout_keys = [base.case_key(str(x)) for x in data["3cycle_case_ids"]]
    if protocol["reserved_three_cycle_case_keys"] != expected_holdout_keys:
        raise ValueError("Reserved three-cycle cases changed")

    predictions: dict[str, dict[int, dict[str, np.ndarray]]] = {
        "reference_8case_200": {}, "reference_10case_200": {}, "continued_10case_250": {},
    }
    evaluations: dict[str, dict[int, dict]] = {name: {} for name in predictions}
    replay_max = 0.0
    torch_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            for seed in base.SEEDS:
                candidate_dir = output / COHORT / f"s{seed}"
                fit_record = json.loads((candidate_dir / "continuation.json").read_text(encoding="utf-8"))
                continuation_history = json.loads((candidate_dir / "continuation_history.json").read_text(encoding="utf-8"))
                if fit_record["completed_updates"] != TOTAL_UPDATES or len(continuation_history) != EXTRA_UPDATES:
                    raise ValueError(f"Unexpected continuation length for seed {seed}")
                if any(not math.isclose(row["learning_rate"], CONTINUATION_LR, rel_tol=0.0, abs_tol=1e-15)
                       for row in continuation_history):
                    raise ValueError(f"Continuation learning rate changed for seed {seed}")
                model = HierarchicalStateOperator.load(candidate_dir / "model.pt")
                prediction = base._predict(model, data)
                stored = _load_predictions(candidate_dir / "holdout_predictions.npz", expected_holdout_keys)
                delta_state = float(np.max(np.abs(stored["states"] - prediction["states"])))
                delta_field = float(np.max(np.abs(stored["fields"] - prediction["fields"])))
                replay_max = max(replay_max, delta_state, delta_field)
                np.testing.assert_array_equal(stored["states"], prediction["states"])
                np.testing.assert_array_equal(stored["fields"], prediction["fields"])
                predictions["continued_10case_250"][seed] = prediction
                evaluations["continued_10case_250"][seed] = _score_by_group(prediction, data)
                if json.loads((candidate_dir / "evaluation.json").read_text(encoding="utf-8")) != evaluations["continued_10case_250"][seed]:
                    raise ValueError(f"Saved evaluation mismatch for seed {seed}")

                for name, source in (
                    ("reference_8case_200", SOURCE_RUN / "eight_case_reference" / f"s{seed}"),
                    ("reference_10case_200", SOURCE_RUN / "ten_case_expanded" / f"s{seed}"),
                ):
                    baseline_prediction = _load_predictions(source / "holdout_predictions.npz", expected_holdout_keys)
                    predictions[name][seed] = baseline_prediction
                    evaluations[name][seed] = _score_by_group(baseline_prediction, data)
    finally:
        torch.set_num_threads(torch_threads)

    comparison = _build_comparison(data, {
        "reference_10case_200": predictions["reference_10case_200"],
        "continued_10case_250": predictions["continued_10case_250"],
    })
    if summary["comparison_to_ten_case_200"] != comparison:
        raise ValueError("Recomputed c3s4 results or registered gates differ from summary")
    for name in ("reference_8case_200", "reference_10case_200", "continued_10case_250"):
        for seed in base.SEEDS:
            saved_group_scores = summary["predictions"][name][str(seed)]["by_parameter"]
            if saved_group_scores != evaluations[name][seed]["by_parameter"]:
                raise ValueError(f"Recomputed saved case metrics differ: {name}, seed={seed}")

    verification = {
        "status": "verified_hro_archived_multicycle_case_exposure_followup",
        "protocol_sha256": _sha(output / "protocol.json"),
        "summary_sha256": _sha(output / "summary.json"),
        "all_artifact_hashes_match": True,
        "all_three_checkpoints_replayed_exactly": replay_max == 0.0,
        "maximum_checkpoint_replay_difference": replay_max,
        "continuation_count": len(base.SEEDS),
        "additional_updates": len(base.SEEDS) * EXTRA_UPDATES,
        "reserved_case_predictions_recomputed": True,
        "strict_gates_recomputed": True,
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
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output, persist=False) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

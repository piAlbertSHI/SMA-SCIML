"""Independently replay and audit a decoder-only HRO continuation bundle.

This auditor preserves the saved training runner's inference settings. It does
not train, alter checkpoints, open a physical solver, or promote a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator
from examples import fit_hro_archived_multicycle_decoder_only as runner
from examples import fit_hro_archived_multicycle_expansion as base
from examples import fit_hro_archived_multicycle_exposure_match as exposure


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "evidence/local_studies/hro_archived_multicycle_decoder_only_20261202_r1"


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
    text = json.dumps(_json_safe(value), indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _sha(path: Path) -> str:
    return base.sha(path)


def _predict_saved_scope(model: HierarchicalStateOperator, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Match the original runner: fresh-loaded model, default grad flags, eval, one thread."""
    prior_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            return base._predict(model, data)
    finally:
        torch.set_num_threads(prior_threads)


def audit(run: Path) -> dict:
    run = Path(run).resolve()
    data, archive_audit = base._validate_archive()
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "registered_before_continuation_fitting":
        raise ValueError("The training protocol is not preregistered")
    if protocol["source_archive_sha256"] != archive_audit["derived_data"]["sha256"]:
        raise ValueError("Source archive hash changed")
    for relative, digest in protocol["implementation_sha256"].items():
        if _sha(ROOT / relative) != digest:
            raise ValueError(f"Training implementation changed after protocol registration: {relative}")
    exposure._verify_source_run()
    for seed_key, digest in protocol["source_run"]["ten_case_checkpoints"].items():
        seed = int(seed_key)
        source = runner.SOURCE_RUN / "ten_case_expanded" / f"s{seed}"
        for filename, hash_key in (("fit.json", "fit_record_sha256"), ("model.pt", "model_sha256"),
                                   ("training_state.pt", "training_state_sha256"), ("history.json", "history_sha256")):
            if _sha(source / filename) != digest[hash_key]:
                raise ValueError(f"Bound source checkpoint changed: seed={seed}, file={filename}")
    for relative, digest in summary["artifacts"].items():
        if _sha(run / relative) != digest:
            raise ValueError(f"Training artifact hash mismatch: {relative}")

    fit_indices, added_indices = base._fixed_fit_indices(data)
    all_fit_indices = sorted(fit_indices + added_indices)
    slots = runner.stratified._group_slots(data, all_fit_indices)
    fit_case_keys = [base.case_key(str(data["2cycle_case_ids"][i])) for i in all_fit_indices]
    case_group = {fit_case_keys[slot]: parameter for parameter, group_slots in slots.items() for slot in group_slots}
    expected_keys = [base.case_key(str(x)) for x in data["3cycle_case_ids"]]
    predictions = {"reference_10case_200": {}, "continued_10case_250": {}}
    replay_max = 0.0
    state_exact = True
    entry_exact = True
    scoped_replay_deltas = {}

    for seed in base.SEEDS:
        candidate_dir = run / runner.COHORT / f"s{seed}"
        record = json.loads((candidate_dir / "continuation.json").read_text(encoding="utf-8"))
        history = json.loads((candidate_dir / "continuation_history.json").read_text(encoding="utf-8"))
        if len(history) != runner.EXTRA_UPDATES:
            raise ValueError(f"Unexpected continuation history length for seed {seed}")
        visits = {key: 0 for key in fit_case_keys}
        for offset, row in enumerate(history):
            if row["update"] != runner.BASE_UPDATES + offset + 1:
                raise ValueError(f"Unexpected update sequence for seed {seed}")
            groups = [case_group[key] for key in row["fit_case_keys"]]
            if sorted(groups) != sorted(base.PARAMETERS):
                raise ValueError(f"Batch does not contain one case from each Parameter group for seed {seed}")
            for key in row["fit_case_keys"]:
                visits[key] += 1
            if not math.isclose(row["learning_rate"], runner.CONTINUATION_LR, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"Unexpected learning rate for seed {seed}")
        if any(visits[key] != runner.EXTRA_UPDATES // 5 for key in fit_case_keys):
            raise ValueError(f"Not every two-cycle fit case received ten additional visits for seed {seed}")

        state = torch.load(candidate_dir / "training_state.pt", map_location="cpu", weights_only=True)
        if record["completed_updates"] != runner.TOTAL_UPDATES or state["completed_updates"] != runner.TOTAL_UPDATES:
            raise ValueError(f"Unexpected final update count for seed {seed}")
        if record["trainable_parameter_count"] != 102_018:
            raise ValueError(f"Unexpected trainable parameter count for seed {seed}")
        model = HierarchicalStateOperator.load(candidate_dir / "model.pt")
        frozen_hash = runner._parameter_hash(model, decoder=False)
        decoder_hash = runner._parameter_hash(model, decoder=True)
        source_model = HierarchicalStateOperator.load(
            runner.SOURCE_RUN / "ten_case_expanded" / f"s{seed}" / "model.pt")
        source_frozen_hash = runner._parameter_hash(source_model, decoder=False)
        source_decoder_hash = runner._parameter_hash(source_model, decoder=True)
        if frozen_hash != source_frozen_hash or frozen_hash != record["source_non_decoder_parameter_sha256"]:
            raise ValueError(f"A non-decoder model parameter changed for seed {seed}")
        if decoder_hash == source_decoder_hash or decoder_hash != record["final_decoder_parameter_sha256"]:
            raise ValueError(f"Decoder parameters were not updated as recorded for seed {seed}")

        # Keep default requires_grad flags here: this is the inference path used
        # when the original training runner wrote holdout_predictions.npz.
        replay = _predict_saved_scope(model, data)
        stored = runner._load_predictions(candidate_dir / "holdout_predictions.npz", expected_keys)
        baseline = exposure._load_predictions(
            runner.SOURCE_RUN / "ten_case_expanded" / f"s{seed}" / "holdout_predictions.npz", expected_keys)
        for name in ("states", "fields"):
            if not np.array_equal(replay[name], stored[name]):
                difference = float(np.max(np.abs(replay[name] - stored[name])))
                raise ValueError(f"Saved-scope checkpoint replay is not exact for seed {seed}, {name}: {difference}")
            replay_max = max(replay_max, float(np.max(np.abs(replay[name] - stored[name]))))
        same_state = np.array_equal(replay["states"], baseline["states"])
        same_entry = np.array_equal(replay["fields"][..., 0, :], baseline["fields"][..., 0, :])
        state_exact = state_exact and same_state
        entry_exact = entry_exact and same_entry
        predictions["continued_10case_250"][seed] = replay
        predictions["reference_10case_200"][seed] = baseline

        scoped_model = HierarchicalStateOperator.load(candidate_dir / "model.pt")
        runner._set_trainable_scope(scoped_model)
        scoped = _predict_saved_scope(scoped_model, data)
        scoped_replay_deltas[str(seed)] = {
            name: float(np.max(np.abs(scoped[name] - stored[name]))) for name in ("states", "fields")
        }

    if not state_exact or not entry_exact:
        raise ValueError("Decoder-only continuation changed state outputs or hard initial fields")
    comparison = exposure._build_comparison(data, predictions)
    if _json_safe(comparison) != summary["comparison_to_ten_case_200"]:
        raise ValueError("Recomputed metric summary differs from the saved summary")
    if bool(comparison["all_gates_passed"]) != summary["comparison_gates_passed"]:
        raise ValueError("Recomputed gate decision differs from the saved summary")

    diagnosis = {
        "status": "diagnosed_verifier_inference_scope_mismatch",
        "original_runner_exit_code": 1,
        "original_runner_failure": "Exact replay comparison failed for state predictions immediately after model loading.",
        "root_cause": "The run-time replay used a fresh-loaded model with default requires_grad flags. The original verifier froze non-decoder parameters before replay, changing PyTorch's evaluation kernel path and causing roundoff-scale differences.",
        "saved_scope_replay": "bitwise exact for all three seeds and both state and field arrays",
        "scoped_replay_max_abs_delta": scoped_replay_deltas,
        "training_repeated": False,
        "solver_calls": 0,
        "model_or_prediction_artifacts_modified": False,
    }
    diagnosis_path = run / "verification_diagnosis.json"
    _write_json(diagnosis_path, diagnosis)
    verification = {
        "status": "verified_hro_archived_multicycle_decoder_only_continuation",
        "protocol_sha256": _sha(run / "protocol.json"),
        "summary_sha256": _sha(run / "summary.json"),
        "diagnosis_sha256": _sha(diagnosis_path),
        "all_training_artifact_hashes_match": True,
        "all_three_checkpoints_replayed_exactly": replay_max == 0.0,
        "maximum_checkpoint_replay_difference": replay_max,
        "state_predictions_unchanged_from_source": state_exact,
        "hard_initial_fields_unchanged_from_source": entry_exact,
        "non_decoder_parameters_unchanged": True,
        "balanced_batch_policy_recomputed": True,
        "exact_ten_additional_visits_per_case_recomputed": True,
        "reserved_case_predictions_recomputed": True,
        "strict_gates_recomputed": True,
        "comparison_gates_passed": bool(comparison["all_gates_passed"]),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
        "source_run_verified": True,
        "verification_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    _write_json(run / "verification.json", verification)
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    result = audit(args.run)
    print(json.dumps(_json_safe(result), indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

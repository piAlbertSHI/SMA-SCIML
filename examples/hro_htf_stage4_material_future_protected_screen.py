"""Screen material-conditioned stage-4 adapters with future-field protection.

The adapter head is the only trainable block. This continuation adds a
material-balanced future HTF term to the local mid-time objective to test
whether the large local gain can be retained without future-field regression.
It uses existing checkpoints and data only.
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

from . import hro_htf_stage4_material_adapter_screen as base
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha


EXPERIMENT_NAME = "hro_htf_stage4_material_future_protected_20261129_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT_NAME
SEEDS = base.SEEDS
FUTURE_WEIGHTS = {
    "material_stage4_htf_future_protected_weight_050": 0.50,
    "material_stage4_htf_future_protected_weight_100": 1.00,
}
ADAPTER_SCALE = 0.10
MID_MASK = np.array([False, True, True, True, True, True, False])
FUTURE_MASK = np.array([False, True, True, True, True, True, True])


def _protected_loss(model, arrays, ids, future_weight: float) -> torch.Tensor:
    times = torch.tensor(base.TIME_INDICES / 49.0, dtype=torch.float64)
    positions = torch.tensor(base.POSITION_INDICES / 100.0, dtype=torch.float64)
    prediction = model(
        arrays["initial"], arrays["control"], 2,
        times=times, positions=positions,
        material_features=base._material_features(ids),
    )
    truth = arrays["fields"][:, 3, 1][:, base.TIME_INDICES][:, :, base.POSITION_INDICES]
    error = (prediction["fields"][:, 3, 1] - truth) / model.decoder.field_scale[1]
    recas = torch.tensor(["_recas_" in case_id.lower() for case_id in ids], dtype=torch.bool)
    reca = ~recas
    mid = torch.as_tensor(MID_MASK)
    future = torch.as_tensor(FUTURE_MASK)
    mid_reca = error[reca][:, mid, :].square().mean()
    mid_recas = error[recas][:, mid, :].square().mean()
    future_reca = error[reca][:, future, :].square().mean()
    future_recas = error[recas][:, future, :].square().mean()
    mid_loss = (mid_reca + 2.0 * mid_recas) / 3.0
    future_loss = (future_reca + future_recas) / 2.0
    return mid_loss + float(future_weight) * future_loss


def _run_branch(destination, source_path, future_weight, seed, fit_arrays, fit_ids, data_hashes):
    original = base._adapter_loss
    base._adapter_loss = lambda model, arrays, ids: _protected_loss(model, arrays, ids, future_weight)
    try:
        return base._run_branch(
            destination, source_path, ADAPTER_SCALE, seed, fit_arrays, fit_ids, data_hashes,
        )
    finally:
        base._adapter_loss = original


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new future-protected adapter directory")
    arrays, all_ids, hashes = training_data()
    if not set(FIT_CASE_IDS + VALIDATION_CASE_IDS).issubset(set(all_ids)):
        raise ValueError("Training split changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_material_future_protected_screen",
        "experiment": EXPERIMENT_NAME,
        "source_root": base.shared.SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_checkpoint_sha256": {str(seed): sha(base.shared._source_path(seed)) for seed in SEEDS},
        "seeds": list(SEEDS), "updates_per_seed": base.UPDATES,
        "learning_rate": base.LEARNING_RATE, "adapter_scale": ADAPTER_SCALE,
        "future_weights": FUTURE_WEIGHTS,
        "fit_case_ids": list(FIT_CASE_IDS), "validation_case_ids": list(VALIDATION_CASE_IDS),
        "data_sha256": hashes,
        "objective": "material-balanced c2s4 HTF mid-time error plus material-balanced c2s4 HTF future error",
        "time_indices": base.TIME_INDICES.tolist(), "position_indices": base.POSITION_INDICES.tolist(),
        "fresh_solver_calls": 0, "sealed_test_cases_opened": False, "candidate_promoted": False,
        "source_code_sha256": {"examples/hro_htf_stage4_material_future_protected_screen.py": sha(Path(__file__))},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "interpretation_limit": "Material-conditioned internal screen. It cannot authorize an HRO default or new-design acceptance without separate test and transfer evidence.",
    }
    write(output / "protocol.json", protocol)
    rows = {"protected_state_reference": []}
    for seed in SEEDS:
        destination = output / "protected_state_reference" / f"s{seed}"
        destination.mkdir(parents=True)
        validation = base._validation(base.shared._source_path(seed), validation_arrays, list(VALIDATION_CASE_IDS))
        write(destination / "validation.json", validation)
        rows["protected_state_reference"].append({"validation": validation, "base": validation["base"]})
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, future_weight in FUTURE_WEIGHTS.items():
            rows[candidate] = []
            for seed in SEEDS:
                destination = output / candidate / f"s{seed}"
                run_summary = _run_branch(destination, base.shared._source_path(seed), future_weight, seed, fit_arrays, list(FIT_CASE_IDS), hashes)
                validation = base._validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
                invariance = base._source_invariance(base.shared._source_path(seed), destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
                if any(value > base.INVARIANCE_TOLERANCE for value in invariance.values()):
                    raise ValueError(f"Future-protected adapter changed a protected output: {invariance}")
                write(destination / "validation.json", validation)
                write(destination / "invariance.json", invariance)
                rows[candidate].append({"validation": validation, "base": validation["base"], "invariance": invariance})
                branch_summaries[f"{candidate}/s{seed}"] = run_summary
    aggregate = base.shared._aggregate(rows)
    gates = base.shared._gate(aggregate)
    summary = {
        "status": "completed_hro_htf_stage4_material_future_protected_screen",
        "fresh_training_calls": len(FUTURE_WEIGHTS) * len(SEEDS), "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False, "candidate_promoted": False,
        "aggregate": aggregate, "gates": gates, "branch_summaries": branch_summaries,
        "total_seconds": float(time.perf_counter() - started), "artifacts": {},
    }
    artifacts = {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "summary.json"
    }
    summary["artifacts"] = artifacts
    write(output / "summary.json", summary)
    return {"status": summary["status"], "selected_candidate": gates["selected_candidate"], "total_seconds": summary["total_seconds"], "fresh_training_calls": summary["fresh_training_calls"], "fresh_solver_calls": 0}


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
    rows = {"protected_state_reference": []}
    for seed in SEEDS:
        saved = json.loads((output / "protected_state_reference" / f"s{seed}/validation.json").read_text(encoding="utf-8"))
        replay = base._validation(base.shared._source_path(seed), validation_arrays, list(VALIDATION_CASE_IDS))
        if not base.shared._records_close(saved, replay):
            raise ValueError(f"Control validation replay mismatch: {seed}")
        rows["protected_state_reference"].append({"validation": replay, "base": replay["base"]})
    for candidate in FUTURE_WEIGHTS:
        rows[candidate] = []
        for seed in SEEDS:
            destination = output / candidate / f"s{seed}"
            saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
            replay = base._validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
            if not base.shared._records_close(saved, replay):
                raise ValueError(f"Adapter validation replay mismatch: {candidate}/s{seed}")
            invariance = json.loads((destination / "invariance.json").read_text(encoding="utf-8"))
            replay_invariance = base._source_invariance(base.shared._source_path(seed), destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
            if not base.shared._records_close(invariance, replay_invariance):
                raise ValueError(f"Adapter invariance replay mismatch: {candidate}/s{seed}")
            rows[candidate].append({"validation": replay, "base": replay["base"], "invariance": invariance})
    aggregate = base.shared._aggregate(rows)
    gates = base.shared._gate(aggregate)
    if not base.shared._records_close(aggregate, summary["aggregate"]) or not base.shared._records_close(gates, summary["gates"]):
        raise ValueError("Future-protected aggregate or gate mismatch")
    if summary["candidate_promoted"] or summary["fresh_solver_calls"] != 0:
        raise ValueError("Future-protected screen cannot promote or call the solver")
    return {"status": "verified_hro_htf_stage4_material_future_protected_screen", "checkpoint_replays": len(FUTURE_WEIGHTS) * len(SEEDS), "selected_candidate": gates["selected_candidate"], "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

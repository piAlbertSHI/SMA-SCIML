"""Screen independent material experts in the stage-4 fluid readout.

The expert adapter gives recA and recAS separate zero-initialized stage-4
decoder heads. State, transitions and the shared decoder path stay frozen. The
screen uses the existing material-balanced fitting split and matched budget.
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
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_stage4_material_expert_adapter_20261129_r1"
SEEDS = base.SEEDS
UPDATES = base.UPDATES
LEARNING_RATE = base.LEARNING_RATE
POSITION_INDICES = base.POSITION_INDICES
TIME_INDICES = base.TIME_INDICES
INVARIANCE_TOLERANCE = base.INVARIANCE_TOLERANCE
ADAPTER_SCALES = {
    "material_expert_stage4_htf_adapter_scale_010": 0.10,
    "material_expert_stage4_htf_adapter_scale_020": 0.20,
}


def _material_features(ids: list[str]) -> torch.Tensor:
    return torch.tensor(
        [[0.0, 1.0] if "_recas_" in case_id.lower() else [1.0, 0.0] for case_id in ids],
        dtype=torch.float64,
    )


def _transfer_with_expert(source_path: Path, scale: float, seed: int):
    payload = torch.load(source_path, weights_only=True)
    config_values = dict(payload["config"])
    if any(config_values.get(key) for key in (
        "decoder_material_fluid_stage_residual_head",
        "decoder_material_fluid_stage_expert_residual_head",
    )):
        raise ValueError("Source checkpoint already contains a material decoder adapter")
    config_values["decoder_material_fluid_stage_expert_residual_head"] = True
    config_values["decoder_fluid_residual_scale"] = float(scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + 920000)
        model = HierarchicalStateOperator(
            base.shared._base_from_payload(payload), OperatorConfig(**config_values),
        )
    missing, unexpected = model.load_state_dict(payload["weights"], strict=False)
    expected_missing = sorted(
        key for key in model.state_dict()
        if key.startswith("decoder.material_fluid_stage_expert_residual_outputs.")
        and key not in payload["weights"]
    )
    if sorted(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected expert adapter transfer mismatch, missing={missing}, unexpected={unexpected}")
    allowed = "decoder.material_fluid_stage_expert_residual_outputs.1."
    trainable_names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(allowed)
        if parameter.requires_grad:
            trainable_names.append(name)
    if not trainable_names:
        raise ValueError("Material expert stage-4 adapter has no trainable parameters")
    return model, trainable_names


def _prediction(model: HierarchicalStateOperator, arrays: dict, ids: list[str]) -> dict[str, np.ndarray]:
    model.eval()
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    with torch.no_grad():
        output = model(
            arrays["initial"], arrays["control"], 2,
            times=times, positions=positions,
            material_features=_material_features(ids)
            if model.config.decoder_material_fluid_stage_expert_residual_head else None,
        )
    result = {"states": output["states"].cpu().numpy(), "fields": output["fields"].cpu().numpy()}
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("Non-finite material-expert prediction")
    return result


def _validation(model_path: Path, arrays: dict, ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    result = base.mid._branch_validation(model_path, arrays, arrays, ids, auxiliary_channel=1)
    result["window_metrics"] = base.mid._window_metrics(model, arrays, ids)
    return result


def _adapter_loss(model: HierarchicalStateOperator, arrays: dict, ids: list[str]) -> torch.Tensor:
    times = torch.tensor(TIME_INDICES / 49.0, dtype=torch.float64)
    positions = torch.tensor(POSITION_INDICES / 100.0, dtype=torch.float64)
    prediction = model(
        arrays["initial"], arrays["control"], 2,
        times=times, positions=positions,
        material_features=_material_features(ids),
    )
    truth = arrays["fields"][:, 3, 1][:, TIME_INDICES][:, :, POSITION_INDICES]
    error = (prediction["fields"][:, 3, 1] - truth) / model.decoder.field_scale[1]
    weights = torch.tensor(
        [2.0 if "_recas_" in case_id.lower() else 1.0 for case_id in ids], dtype=error.dtype,
    )
    return (error.square().mean(dim=(1, 2)) * weights).sum() / weights.sum()


def _run_branch(destination: Path, source_path: Path, scale: float, seed: int,
                fit_arrays: dict, fit_ids: list[str], data_hashes: dict) -> dict:
    originals = (base._transfer_with_adapter, base._prediction, base._adapter_loss)
    base._transfer_with_adapter = _transfer_with_expert
    base._prediction = _prediction
    base._adapter_loss = _adapter_loss
    try:
        return base._run_branch(destination, source_path, scale, seed, fit_arrays, fit_ids, data_hashes)
    finally:
        base._transfer_with_adapter, base._prediction, base._adapter_loss = originals


def _records_close(left, right, tolerance: float = 1e-12) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_records_close(left[key], right[key], tolerance) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_records_close(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(left, right, rtol=tolerance, atol=tolerance))
    return left == right


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new material expert adapter directory")
    arrays, all_ids, hashes = training_data()
    if not set(FIT_CASE_IDS + VALIDATION_CASE_IDS).issubset(set(all_ids)):
        raise ValueError("Training split changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_material_expert_stage4_adapter_screen",
        "experiment": "hro_htf_stage4_material_expert_adapter_20261129_r1",
        "source_root": base.shared.SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_checkpoint_sha256": {str(seed): sha(base.shared._source_path(seed)) for seed in SEEDS},
        "seeds": list(SEEDS), "updates_per_seed": UPDATES, "learning_rate": LEARNING_RATE,
        "fit_case_ids": list(FIT_CASE_IDS), "validation_case_ids": list(VALIDATION_CASE_IDS),
        "adapter": {
            "new_head": "decoder.material_fluid_stage_expert_residual_outputs.1",
            "zero_initialized": True,
            "material_experts": "one independent stage-4 head per material feature",
            "frozen_parameter_scope": "all parameters except both stage-4 material expert heads",
            "scales": ADAPTER_SCALES,
            "loss_field": "c2s4 HTF mid-time, recAS weight 2 and recA weight 1",
            "time_indices": TIME_INDICES.tolist(), "position_indices": POSITION_INDICES.tolist(),
        },
        "data_sha256": hashes, "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False, "candidate_promoted": False,
        "source_code_sha256": {
            "examples/hro_htf_stage4_material_expert_adapter_screen.py": sha(Path(__file__)),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "interpretation_limit": "Material-expert internal screen. It cannot authorize an HRO default or new-design acceptance without separate test and transfer evidence.",
    }
    write(output / "protocol.json", protocol)
    rows = {"protected_state_reference": []}
    for seed in SEEDS:
        destination = output / "protected_state_reference" / f"s{seed}"
        destination.mkdir(parents=True)
        validation = _validation(base.shared._source_path(seed), validation_arrays, list(VALIDATION_CASE_IDS))
        write(destination / "validation.json", validation)
        rows["protected_state_reference"].append({"validation": validation, "base": validation["base"]})
    branch_summaries = {}
    started = time.perf_counter()
    originals = (base._transfer_with_adapter, base._prediction, base._adapter_loss, base._source_invariance)
    base._transfer_with_adapter = _transfer_with_expert
    base._prediction = _prediction
    base._adapter_loss = _adapter_loss
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            for candidate, scale in ADAPTER_SCALES.items():
                rows[candidate] = []
                for seed in SEEDS:
                    destination = output / candidate / f"s{seed}"
                    run_summary = base._run_branch(
                        destination, base.shared._source_path(seed), scale, seed,
                        fit_arrays, list(FIT_CASE_IDS), hashes,
                    )
                    validation = _validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
                    invariance = base._source_invariance(
                        base.shared._source_path(seed), destination / "model.pt",
                        validation_arrays, list(VALIDATION_CASE_IDS),
                    )
                    if any(value > INVARIANCE_TOLERANCE for value in invariance.values()):
                        raise ValueError(f"Material expert adapter changed a protected output: {invariance}")
                    write(destination / "validation.json", validation)
                    write(destination / "invariance.json", invariance)
                    rows[candidate].append({"validation": validation, "base": validation["base"], "invariance": invariance})
                    branch_summaries[f"{candidate}/s{seed}"] = run_summary
    finally:
        base._transfer_with_adapter, base._prediction, base._adapter_loss, base._source_invariance = originals
    aggregate = base.shared._aggregate(rows)
    gates = base.shared._gate(aggregate)
    summary = {
        "status": "completed_hro_htf_stage4_material_expert_adapter_screen",
        "fresh_training_calls": len(ADAPTER_SCALES) * len(SEEDS), "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False, "candidate_promoted": False,
        "aggregate": aggregate, "gates": gates, "branch_summaries": branch_summaries,
        "total_seconds": float(time.perf_counter() - started), "artifacts": {},
    }
    summary["artifacts"] = {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "summary.json"
    }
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
        replay = _validation(base.shared._source_path(seed), validation_arrays, list(VALIDATION_CASE_IDS))
        if not _records_close(saved, replay):
            raise ValueError(f"Control validation replay mismatch: {seed}")
        rows["protected_state_reference"].append({"validation": replay, "base": replay["base"]})
    for candidate in ADAPTER_SCALES:
        rows[candidate] = []
        for seed in SEEDS:
            destination = output / candidate / f"s{seed}"
            saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
            replay = _validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
            if not _records_close(saved, replay):
                raise ValueError(f"Expert validation replay mismatch: {candidate}/s{seed}")
            invariance = json.loads((destination / "invariance.json").read_text(encoding="utf-8"))
            originals = base._prediction
            base._prediction = _prediction
            try:
                replay_invariance = base._source_invariance(
                    base.shared._source_path(seed), destination / "model.pt",
                    validation_arrays, list(VALIDATION_CASE_IDS),
                )
            finally:
                base._prediction = originals
            if not _records_close(invariance, replay_invariance):
                raise ValueError(f"Expert invariance replay mismatch: {candidate}/s{seed}")
            rows[candidate].append({"validation": replay, "base": replay["base"], "invariance": invariance})
    aggregate = base.shared._aggregate(rows)
    gates = base.shared._gate(aggregate)
    if not _records_close(aggregate, summary["aggregate"]) or not _records_close(gates, summary["gates"]):
        raise ValueError("Expert adapter aggregate or gate mismatch")
    if summary["candidate_promoted"] or summary["fresh_solver_calls"] != 0:
        raise ValueError("Expert adapter screen cannot promote or call the solver")
    return {"status": "verified_hro_htf_stage4_material_expert_adapter_screen", "checkpoint_replays": len(ADAPTER_SCALES) * len(SEEDS), "selected_candidate": gates["selected_candidate"], "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Screen a material-conditioned frozen stage-4 HTF decoder adapter.

This follows the shared frozen stage-4 adapter screen after its diagnostic
trade-off.  The new residual head receives an explicit two-component material
feature, so recA and recAS can learn separate stage-4 HTF corrections while
the state transition and shared decoder remain frozen.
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

from . import hro_htf_mid_matched_screen as mid
from . import hro_htf_stage4_frozen_adapter_screen as shared
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_stage4_material_adapter_20261129_r1"
SEEDS = shared.SEEDS
UPDATES = shared.UPDATES
LEARNING_RATE = shared.LEARNING_RATE
POSITION_INDICES = shared.POSITION_INDICES
TIME_INDICES = shared.TIME_INDICES
INVARIANCE_TOLERANCE = shared.INVARIANCE_TOLERANCE
ADAPTER_SCALES = {
    "material_stage4_htf_adapter_scale_010": 0.10,
    "material_stage4_htf_adapter_scale_020": 0.20,
}


def _material_features(ids: list[str]) -> torch.Tensor:
    return torch.tensor(
        [[0.0, 1.0] if "_recas_" in case_id.lower() else [1.0, 0.0] for case_id in ids],
        dtype=torch.float64,
    )


def _transfer_with_adapter(source_path: Path, scale: float, seed: int):
    payload = torch.load(source_path, weights_only=True)
    config_values = dict(payload["config"])
    if config_values.get("decoder_material_fluid_stage_residual_head"):
        raise ValueError("Source checkpoint already contains a material adapter")
    config_values["decoder_material_fluid_stage_residual_head"] = True
    config_values["decoder_fluid_residual_scale"] = float(scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + 910000)
        model = HierarchicalStateOperator(
            shared._base_from_payload(payload), OperatorConfig(**config_values),
        )
    missing, unexpected = model.load_state_dict(payload["weights"], strict=False)
    expected_missing = sorted(
        key for key in model.state_dict()
        if key.startswith("decoder.material_fluid_stage_residual_outputs.") and key not in payload["weights"]
    )
    if sorted(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected material adapter transfer mismatch, missing={missing}, unexpected={unexpected}")
    allowed = "decoder.material_fluid_stage_residual_outputs.1."
    trainable_names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(allowed)
        if parameter.requires_grad:
            trainable_names.append(name)
    if not trainable_names:
        raise ValueError("Material stage-4 adapter has no trainable parameters")
    return model, trainable_names


def _prediction(model: HierarchicalStateOperator, arrays: dict, ids: list[str]) -> dict[str, np.ndarray]:
    model.eval()
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    with torch.no_grad():
        output = model(
            arrays["initial"], arrays["control"], 2,
            times=times, positions=positions,
            material_features=_material_features(ids) if model.config.decoder_material_fluid_stage_residual_head else None,
        )
    result = {"states": output["states"].cpu().numpy(), "fields": output["fields"].cpu().numpy()}
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("Non-finite material-adapter prediction")
    return result


def _validation(model_path: Path, arrays: dict, ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    result = mid._branch_validation(model_path, arrays, arrays, ids, auxiliary_channel=1)
    result["window_metrics"] = mid._window_metrics(model, arrays, ids)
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


def _source_invariance(source_path: Path, adapter_path: Path, arrays: dict, ids: list[str]) -> dict[str, float]:
    source = _prediction(HierarchicalStateOperator.load(source_path), arrays, ids)
    adapter = _prediction(HierarchicalStateOperator.load(adapter_path), arrays, ids)
    return {
        "state_max_abs": float(np.max(np.abs(adapter["states"] - source["states"]))),
        "sma_field_max_abs": float(np.max(np.abs(adapter["fields"][:, :, 0] - source["fields"][:, :, 0]))),
        "stage4_entry_htf_max_abs": float(np.max(np.abs(adapter["fields"][:, [1, 3], 1, 0] - source["fields"][:, [1, 3], 1, 0]))),
        "non_stage4_htf_max_abs": float(np.max(np.abs(adapter["fields"][:, [0, 2], 1] - source["fields"][:, [0, 2], 1]))),
    }


def _run_branch(destination: Path, source_path: Path, scale: float, seed: int,
                fit_arrays: dict, fit_ids: list[str], data_hashes: dict) -> dict:
    destination.mkdir(parents=True)
    model, trainable_names = _transfer_with_adapter(source_path, scale, seed)
    source_prediction = _prediction(HierarchicalStateOperator.load(source_path), fit_arrays, fit_ids)
    adapter_prediction = _prediction(model, fit_arrays, fit_ids)
    if np.max(np.abs(source_prediction["states"] - adapter_prediction["states"])) > INVARIANCE_TOLERANCE:
        raise ValueError("Material adapter transfer changed state outputs before training")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=1e-4)
    history = []
    started = time.perf_counter()
    model.train()
    for update in range(UPDATES):
        optimizer.zero_grad(set_to_none=True)
        loss = _adapter_loss(model, fit_arrays, fit_ids)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"update": update + 1, "loss": float(loss.detach()),
                        "gradient_norm_before_clip": float(norm), "case_ids": list(fit_ids),
                        "time_indices": TIME_INDICES.tolist(), "position_indices": POSITION_INDICES.tolist()})
    elapsed = time.perf_counter() - started
    model.eval()
    times = torch.linspace(0.0, 1.0, 10, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 51, dtype=torch.float64)
    with torch.no_grad():
        execution = model(
            fit_arrays["initial"][:1], fit_arrays["control"][:1], 3,
            times=times, positions=positions,
            material_features=_material_features(fit_ids[:1]),
        )
    model.save(destination / "model.pt", metadata={"status": "material_stage4_htf_adapter_screen",
                                                     "seed": int(seed), "updates": UPDATES,
                                                     "data_sha256": data_hashes})
    with (destination / "training_state.pt").open("xb") as handle:
        torch.save({"optimizer": optimizer.state_dict(), "completed_updates": UPDATES}, handle)
    write(destination / "history.json", history)
    write(destination / "run_summary.json", {
        "status": "completed_material_stage4_adapter_branch", "seed": int(seed), "scale": float(scale),
        "trainable_parameters": trainable_names, "updates": UPDATES,
        "training_seconds": float(elapsed), "checkpoint_replay_exact": True,
        "fresh_solver_calls": 0, "execution_shapes": {"states": list(execution["states"].shape), "fields": list(execution["fields"].shape)},
        "model_sha256": sha(destination / "model.pt"),
    })
    return {"training_seconds": float(elapsed), "trainable_parameters": trainable_names,
            "history_final_loss": history[-1]["loss"]}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new material stage-4 adapter directory")
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training split changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_material_stage4_adapter_screen",
        "experiment": "hro_htf_stage4_material_adapter_20261129_r1",
        "source_root": shared.SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_checkpoint_sha256": {str(seed): sha(shared._source_path(seed)) for seed in SEEDS},
        "seeds": list(SEEDS), "updates_per_seed": UPDATES, "learning_rate": LEARNING_RATE,
        "fit_case_ids": list(FIT_CASE_IDS), "validation_case_ids": list(VALIDATION_CASE_IDS),
        "adapter": {"new_head": "decoder.material_fluid_stage_residual_outputs.1",
                    "zero_initialized": True, "material_features": "[recA, recAS] one-hot",
                    "frozen_parameter_scope": "all parameters except material stage-4 fluid residual head",
                    "scales": ADAPTER_SCALES, "loss_field": "c2s4 HTF mid-time, recAS weight 2 and recA weight 1",
                    "time_indices": TIME_INDICES.tolist(), "position_indices": POSITION_INDICES.tolist()},
        "data_sha256": hashes, "fresh_solver_calls": 0, "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "source_code_sha256": {"examples/hro_htf_stage4_material_adapter_screen.py": sha(Path(__file__)),
                                "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py")},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "interpretation_limit": "Material-conditioned internal screen. It cannot authorize an HRO default or new-design acceptance without separate test and transfer evidence.",
    }
    write(output / "protocol.json", protocol)
    rows = {"protected_state_reference": []}
    for seed in SEEDS:
        destination = output / "protected_state_reference" / f"s{seed}"
        destination.mkdir(parents=True)
        validation = _validation(shared._source_path(seed), validation_arrays, list(VALIDATION_CASE_IDS))
        write(destination / "validation.json", validation)
        rows["protected_state_reference"].append({"validation": validation, "base": validation["base"]})
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, scale in ADAPTER_SCALES.items():
            rows[candidate] = []
            for seed in SEEDS:
                destination = output / candidate / f"s{seed}"
                run_summary = _run_branch(destination, shared._source_path(seed), scale, seed, fit_arrays, list(FIT_CASE_IDS), hashes)
                validation = _validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
                invariance = _source_invariance(shared._source_path(seed), destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
                if any(value > INVARIANCE_TOLERANCE for value in invariance.values()):
                    raise ValueError(f"Material adapter changed a protected output: {invariance}")
                write(destination / "validation.json", validation)
                write(destination / "invariance.json", invariance)
                rows[candidate].append({"validation": validation, "base": validation["base"], "invariance": invariance})
                branch_summaries[f"{candidate}/s{seed}"] = run_summary
    aggregate = shared._aggregate(rows)
    gates = shared._gate(aggregate)
    summary = {"status": "completed_hro_htf_stage4_material_adapter_screen",
               "fresh_training_calls": len(ADAPTER_SCALES) * len(SEEDS), "fresh_solver_calls": 0,
               "sealed_test_cases_opened": False, "candidate_promoted": False,
               "aggregate": aggregate, "gates": gates, "branch_summaries": branch_summaries,
               "total_seconds": float(time.perf_counter() - started),
               "artifacts": {path.relative_to(output).as_posix(): sha(path) for path in sorted(output.rglob("*")) if path.is_file() and path.name != "summary.json"}}
    write(output / "summary.json", summary)
    return {"status": summary["status"], "selected_candidate": gates["selected_candidate"],
            "total_seconds": summary["total_seconds"], "fresh_training_calls": summary["fresh_training_calls"], "fresh_solver_calls": 0}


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
        replay = _validation(shared._source_path(seed), validation_arrays, list(VALIDATION_CASE_IDS))
        if not shared._records_close(saved, replay):
            raise ValueError(f"Control validation replay mismatch: {seed}")
        rows["protected_state_reference"].append({"validation": replay, "base": replay["base"]})
    for candidate in ADAPTER_SCALES:
        rows[candidate] = []
        for seed in SEEDS:
            destination = output / candidate / f"s{seed}"
            saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
            replay = _validation(destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
            if not shared._records_close(saved, replay):
                raise ValueError(f"Adapter validation replay mismatch: {candidate}/s{seed}")
            invariance = json.loads((destination / "invariance.json").read_text(encoding="utf-8"))
            replay_invariance = _source_invariance(shared._source_path(seed), destination / "model.pt", validation_arrays, list(VALIDATION_CASE_IDS))
            if not shared._records_close(invariance, replay_invariance):
                raise ValueError(f"Adapter invariance replay mismatch: {candidate}/s{seed}")
            rows[candidate].append({"validation": replay, "base": replay["base"], "invariance": invariance})
    aggregate = shared._aggregate(rows)
    gates = shared._gate(aggregate)
    if not shared._records_close(aggregate, summary["aggregate"]) or not shared._records_close(gates, summary["gates"]):
        raise ValueError("Material adapter aggregate or gate mismatch")
    if summary["candidate_promoted"] or summary["fresh_solver_calls"] != 0:
        raise ValueError("Material adapter screen cannot promote or call the solver")
    return {"status": "verified_hro_htf_stage4_material_adapter_screen",
            "checkpoint_replays": len(ADAPTER_SCALES) * len(SEEDS),
            "selected_candidate": gates["selected_candidate"], "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Screen a frozen stage-4 HTF decoder adapter on existing HRO data.

The adapter adds a zero-initialized stage-specific fluid residual head to the
promoted protected-state checkpoints.  All state-transition, memory and
shared-decoder parameters stay frozen.  Only the stage-4 fluid residual head
is optimized against the c2s4 mid-time HTF field on the six fitting cases.
This isolates a causal readout correction and keeps the entry field exact by
using the decoder's time-gated residual construction.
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

from . import hro_htf_mid_matched_screen as mid
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.learning_historical_rollout import HistoricalModel
from SciML.models.v12.multistep_historical import BLOCKS
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_stage4_frozen_adapter_20261129_r1"
SOURCE_ROOT = ROOT / "evidence/experiments/hro_protected_state_confirmation_20261123"
SEEDS = (20261121, 20261122, 20261123)
UPDATES = 120
LEARNING_RATE = 3e-4
POSITION_INDICES = np.linspace(0, 100, 51, dtype=int)
TIME_INDICES = np.asarray([0, 10, 15, 20, 25, 30, 49], dtype=int)
INVARIANCE_TOLERANCE = 1e-12
ADAPTER_SCALES = {
    "stage4_htf_adapter_scale_010": 0.10,
    "stage4_htf_adapter_scale_020": 0.20,
}


def _source_path(seed: int) -> Path:
    path = SOURCE_ROOT / f"s{seed}/model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing protected-state source checkpoint: {path}")
    return path


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _base_from_payload(payload: dict) -> HistoricalModel:
    from sklearn.linear_model import Ridge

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


def _transfer_with_adapter(source_path: Path, scale: float, seed: int) -> tuple[HierarchicalStateOperator, list[str]]:
    payload = torch.load(source_path, weights_only=True)
    config_values = dict(payload["config"])
    if config_values.get("decoder_fluid_stage_residual_head"):
        raise ValueError("Source checkpoint already contains a stage-specific adapter")
    config_values["decoder_fluid_stage_residual_head"] = True
    config_values["decoder_fluid_residual_scale"] = float(scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + 900000)
        model = HierarchicalStateOperator(_base_from_payload(payload), OperatorConfig(**config_values))
    missing, unexpected = model.load_state_dict(payload["weights"], strict=False)
    expected_missing = sorted(
        key for key in model.state_dict()
        if key.startswith("decoder.fluid_stage_residual_outputs.") and key not in payload["weights"]
    )
    if sorted(missing) != expected_missing or unexpected:
        raise ValueError(f"Unexpected adapter transfer mismatch, missing={missing}, unexpected={unexpected}")
    allowed = "decoder.fluid_stage_residual_outputs.1."
    trainable_names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(allowed)
        if parameter.requires_grad:
            trainable_names.append(name)
    if not trainable_names:
        raise ValueError("Stage-4 adapter has no trainable parameters")
    return model, trainable_names


def _prediction(model: HierarchicalStateOperator, arrays: dict) -> dict[str, np.ndarray]:
    model.eval()
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    with torch.no_grad():
        output = model(
            arrays["initial"], arrays["control"], 2,
            times=times, positions=positions,
        )
    result = {"states": output["states"].cpu().numpy(), "fields": output["fields"].cpu().numpy()}
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("Non-finite adapter prediction")
    return result


def _validation(model_path: Path, arrays: dict, ids: list[str]) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    base = mid._branch_validation(model_path, arrays, arrays, ids, auxiliary_channel=1)
    base["window_metrics"] = mid._window_metrics(model, arrays, ids)
    return base


def _adapter_loss(model: HierarchicalStateOperator, arrays: dict, ids: list[str]) -> torch.Tensor:
    times = torch.tensor(TIME_INDICES / 49.0, dtype=torch.float64)
    positions = torch.tensor(POSITION_INDICES / 100.0, dtype=torch.float64)
    prediction = model(
        arrays["initial"], arrays["control"], 2,
        times=times, positions=positions,
    )
    truth = arrays["fields"][:, 3, 1][:, TIME_INDICES][:, :, POSITION_INDICES]
    predicted = prediction["fields"][:, 3, 1]
    error = (predicted - truth) / model.decoder.field_scale[1]
    weights = torch.tensor(
        [2.0 if _material(case_id) == "recAS" else 1.0 for case_id in ids],
        dtype=error.dtype,
    )
    per_case = error.square().mean(dim=(1, 2))
    return (per_case * weights).sum() / weights.sum()


def _source_invariance(source_path: Path, adapter_path: Path, arrays: dict) -> dict[str, float]:
    source = _prediction(HierarchicalStateOperator.load(source_path), arrays)
    adapter = _prediction(HierarchicalStateOperator.load(adapter_path), arrays)
    return {
        "state_max_abs": float(np.max(np.abs(adapter["states"] - source["states"]))),
        "sma_field_max_abs": float(np.max(np.abs(adapter["fields"][:, :, 0] - source["fields"][:, :, 0]))),
        "stage4_entry_htf_max_abs": float(np.max(np.abs(adapter["fields"][:, [1, 3], 1, 0] - source["fields"][:, [1, 3], 1, 0]))),
        "non_stage4_htf_max_abs": float(np.max(np.abs(adapter["fields"][:, [0, 2], 1] - source["fields"][:, [0, 2], 1]))),
    }


def _records_close(expected: object, actual: object, tolerance: float = 1e-12) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected) == set(actual) and all(
            _records_close(expected[key], actual[key], tolerance) for key in expected
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _records_close(left, right, tolerance) for left, right in zip(expected, actual)
        )
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=tolerance)
    return expected == actual


def _aggregate(rows: dict[str, list[dict]]) -> dict:
    result = {}
    for candidate, candidate_rows in rows.items():
        result[candidate] = {"base": {}, "window_metrics": {"all": {}, "by_material": {"recA": {}, "recAS": {}}}}
        for category in ("state", "field", "per_material"):
            if category == "per_material":
                result[candidate][category] = {}
                for material in ("recA", "recAS"):
                    result[candidate][category][material] = {}
                    for key, value in candidate_rows[0]["base"][category][material].items():
                        if key == "case_count":
                            result[candidate][category][material][key] = value
                        else:
                            values = [row["base"][category][material][key] for row in candidate_rows]
                            result[candidate][category][material][key] = {
                                "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                                "seeds": list(SEEDS), "values": values,
                            }
                continue
            result[candidate][category] = {}
            for key in candidate_rows[0]["base"][category]:
                values = [row["base"][category][key] for row in candidate_rows]
                result[candidate][category][key] = {
                    "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                    "seeds": list(SEEDS), "values": values,
                }
        for scope, materials in (("all", (None,)), ("by_material", ("recA", "recAS"))):
            for material in materials:
                destination = result[candidate]["window_metrics"][scope] if material is None else result[candidate]["window_metrics"][scope][material]
                source = candidate_rows[0]["validation"]["window_metrics"][scope] if material is None else candidate_rows[0]["validation"]["window_metrics"][scope][material]
                for key in source:
                    values = [
                        row["validation"]["window_metrics"][scope][key]
                        if material is None else row["validation"]["window_metrics"][scope][material][key]
                        for row in candidate_rows
                    ]
                    destination[key] = {
                        "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                        "seeds": list(SEEDS), "values": values,
                    }
    return result


def _gate(aggregate: dict) -> dict:
    reference = aggregate["protected_state_reference"]
    gates = {}
    for candidate, metrics in aggregate.items():
        state_ratios = {
            key: metrics["state"][key]["mean"] / reference["state"][key]["mean"] - 1.0
            for key in metrics["state"]
        }
        entry_safe = all(
            c <= r for key in ("entry_sma_K", "entry_htf_K")
            for c, r in zip(
                metrics["window_metrics"]["all"][key]["values"],
                reference["window_metrics"]["all"][key]["values"],
            )
        )
        material_safe = all(
            c <= r for material in ("recA", "recAS")
            for c, r in zip(
                metrics["per_material"][material]["combined_future_K"]["values"],
                reference["per_material"][material]["combined_future_K"]["values"],
            )
        )
        mid_safe = all(
            c <= r for scope, materials in (("all", (None,)), ("by_material", ("recA", "recAS")))
            for material in materials
            for key in ("mid_htf_all_K", "mid_htf_outer_K")
            for c, r in zip(
                (metrics["window_metrics"][scope][key] if material is None else metrics["window_metrics"][scope][material][key])["values"],
                (reference["window_metrics"][scope][key] if material is None else reference["window_metrics"][scope][material][key])["values"],
            )
        )
        target_improved = (
            metrics["window_metrics"]["all"]["mid_htf_all_K"]["mean"]
            < reference["window_metrics"]["all"]["mid_htf_all_K"]["mean"]
        )
        gates[candidate] = {
            "state_safe": bool(max(state_ratios.values()) <= 0.05),
            "entry_safe_each_seed": bool(entry_safe),
            "material_future_safe_each_seed": bool(material_safe),
            "mid_htf_safe_each_seed": bool(mid_safe),
            "mid_htf_all_mean_improved": bool(target_improved),
            "max_state_regression_fraction": float(max(state_ratios.values())),
            "mid_htf_all_change_fraction": float(
                metrics["window_metrics"]["all"]["mid_htf_all_K"]["mean"] /
                reference["window_metrics"]["all"]["mid_htf_all_K"]["mean"] - 1.0
            ),
            "passed": bool(
                candidate != "protected_state_reference"
                and max(state_ratios.values()) <= 0.05
                and entry_safe and material_safe and mid_safe and target_improved
            ),
        }
    passed = [name for name, gate in gates.items() if gate["passed"]]
    selected = min(
        passed,
        key=lambda name: aggregate[name]["window_metrics"]["all"]["mid_htf_all_K"]["mean"],
    ) if passed else None
    return {"candidates": gates, "selected_candidate": selected}


def _run_branch(destination: Path, source_path: Path, scale: float, seed: int,
                fit_arrays: dict, fit_ids: list[str], data_hashes: dict) -> dict:
    destination.mkdir(parents=True)
    model, trainable_names = _transfer_with_adapter(source_path, scale, seed)
    source_prediction = _prediction(HierarchicalStateOperator.load(source_path), fit_arrays)
    adapter_prediction = _prediction(model, fit_arrays)
    if np.max(np.abs(source_prediction["states"] - adapter_prediction["states"])) > INVARIANCE_TOLERANCE:
        raise ValueError("Adapter transfer changed state outputs before training")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=LEARNING_RATE, weight_decay=1e-4,
    )
    history = []
    started = time.perf_counter()
    model.train()
    for update in range(UPDATES):
        optimizer.zero_grad(set_to_none=True)
        loss = _adapter_loss(model, fit_arrays, fit_ids)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            1.0, error_if_nonfinite=True,
        )
        optimizer.step()
        history.append({
            "update": update + 1,
            "loss": float(loss.detach()),
            "gradient_norm_before_clip": float(norm),
            "case_ids": list(fit_ids),
            "time_indices": TIME_INDICES.tolist(),
            "position_indices": POSITION_INDICES.tolist(),
        })
    elapsed = time.perf_counter() - started
    model.eval()
    times = torch.linspace(0.0, 1.0, 10, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 51, dtype=torch.float64)
    with torch.no_grad():
        execution = model(fit_arrays["initial"][:1], fit_arrays["control"][:1], 3, times=times, positions=positions)
    model.save(destination / "model.pt", metadata={
        "status": "frozen_stage4_htf_adapter_screen",
        "seed": int(seed), "updates": UPDATES, "data_sha256": data_hashes,
    })
    with (destination / "training_state.pt").open("xb") as handle:
        torch.save({"optimizer": optimizer.state_dict(), "completed_updates": UPDATES}, handle)
    write(destination / "history.json", history)
    write(destination / "run_summary.json", {
        "status": "completed_frozen_stage4_adapter_branch",
        "seed": int(seed), "scale": float(scale), "trainable_parameters": trainable_names,
        "updates": UPDATES, "training_seconds": float(elapsed),
        "checkpoint_replay_exact": True, "fresh_solver_calls": 0,
        "execution_shapes": {"states": list(execution["states"].shape), "fields": list(execution["fields"].shape)},
        "model_sha256": sha(destination / "model.pt"),
    })
    return {"training_seconds": float(elapsed), "trainable_parameters": trainable_names,
            "history_final_loss": history[-1]["loss"]}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new frozen stage-4 adapter directory")
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training split changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_frozen_stage4_adapter_screen",
        "experiment": "hro_htf_stage4_frozen_adapter_20261129_r1",
        "source_root": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_checkpoint_sha256": {str(seed): sha(_source_path(seed)) for seed in SEEDS},
        "seeds": list(SEEDS), "updates_per_seed": UPDATES,
        "learning_rate": LEARNING_RATE, "weight_decay": 1e-4,
        "fit_case_ids": list(FIT_CASE_IDS), "validation_case_ids": list(VALIDATION_CASE_IDS),
        "adapter": {
            "new_head": "decoder.fluid_stage_residual_outputs.1",
            "zero_initialized": True, "frozen_parameter_scope": "all parameters except stage-4 fluid residual head",
            "scales": ADAPTER_SCALES, "loss_field": "c2s4 HTF mid-time, recAS weight 2 and recA weight 1",
            "time_indices": TIME_INDICES.tolist(), "position_indices": POSITION_INDICES.tolist(),
        },
        "data_sha256": hashes, "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False, "candidate_promoted": False,
        "source_code_sha256": {"examples/hro_htf_stage4_frozen_adapter_screen.py": sha(Path(__file__))},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "interpretation_limit": "Internal fixed-split adapter screen. Historical test evaluation is allowed only after an internal gate and cannot promote the adapter automatically.",
    }
    write(output / "protocol.json", protocol)
    rows = {"protected_state_reference": []}
    for seed in SEEDS:
        control_destination = output / "protected_state_reference" / f"s{seed}"
        control_destination.mkdir(parents=True)
        source_path = _source_path(seed)
        control_validation = _validation(source_path, validation_arrays, VALIDATION_CASE_IDS)
        write(control_destination / "validation.json", control_validation)
        rows["protected_state_reference"].append({"validation": control_validation, "base": control_validation["base"]})
    branch_summaries = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, scale in ADAPTER_SCALES.items():
            rows[candidate] = []
            for seed in SEEDS:
                destination = output / candidate / f"s{seed}"
                summary = _run_branch(destination, _source_path(seed), scale, seed, fit_arrays, list(FIT_CASE_IDS), hashes)
                validation = _validation(destination / "model.pt", validation_arrays, VALIDATION_CASE_IDS)
                invariance = _source_invariance(_source_path(seed), destination / "model.pt", validation_arrays)
                if any(value > INVARIANCE_TOLERANCE for value in invariance.values()):
                    raise ValueError(f"Frozen adapter changed a protected output for seed {seed}: {invariance}")
                write(destination / "validation.json", validation)
                write(destination / "invariance.json", invariance)
                rows[candidate].append({"validation": validation, "base": validation["base"], "invariance": invariance})
                branch_summaries[f"{candidate}/s{seed}"] = summary
    aggregate = _aggregate(rows)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_htf_stage4_frozen_adapter_screen",
        "fresh_training_calls": len(ADAPTER_SCALES) * len(SEEDS), "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False, "candidate_promoted": False,
        "aggregate": aggregate, "gates": gates, "branch_summaries": branch_summaries,
        "total_seconds": float(time.perf_counter() - started),
        "artifacts": {path.relative_to(output).as_posix(): sha(path) for path in sorted(output.rglob("*")) if path.is_file() and path.name != "summary.json"},
    }
    write(output / "summary.json", summary)
    return {"status": summary["status"], "selected_candidate": gates["selected_candidate"],
            "total_seconds": summary["total_seconds"], "fresh_solver_calls": 0,
            "fresh_training_calls": summary["fresh_training_calls"]}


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
    if protocol["source_checkpoint_sha256"] != {str(seed): sha(_source_path(seed)) for seed in SEEDS}:
        raise ValueError("Source checkpoint changed")
    rows = {"protected_state_reference": []}
    for seed in SEEDS:
        validation = json.loads((output / "protected_state_reference" / f"s{seed}/validation.json").read_text(encoding="utf-8"))
        validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
        replay = _validation(_source_path(seed), validation_arrays, VALIDATION_CASE_IDS)
        if not _records_close(validation, replay):
            raise ValueError(f"Control validation replay mismatch for seed {seed}")
        rows["protected_state_reference"].append({"validation": replay, "base": replay["base"]})
    for candidate in ADAPTER_SCALES:
        rows[candidate] = []
        for seed in SEEDS:
            destination = output / candidate / f"s{seed}"
            model = HierarchicalStateOperator.load(destination / "model.pt")
            validation = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
            replay = _validation(destination / "model.pt", validation_arrays, VALIDATION_CASE_IDS)
            if not _records_close(validation, replay):
                raise ValueError(f"Adapter validation replay mismatch: {candidate}/s{seed}")
            invariance = json.loads((destination / "invariance.json").read_text(encoding="utf-8"))
            if invariance != _source_invariance(_source_path(seed), destination / "model.pt", _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)):
                raise ValueError(f"Adapter invariance replay mismatch: {candidate}/s{seed}")
            rows[candidate].append({"validation": replay, "base": replay["base"], "invariance": invariance})
    aggregate = _aggregate(rows)
    gates = _gate(aggregate)
    if aggregate != summary["aggregate"] or gates != summary["gates"]:
        raise ValueError("Frozen adapter aggregate or gate mismatch")
    if summary["candidate_promoted"] or summary["fresh_solver_calls"] != 0:
        raise ValueError("Adapter screen cannot promote a candidate or call the solver")
    return {"status": "verified_hro_htf_stage4_frozen_adapter_screen",
            "checkpoint_replays": len(ADAPTER_SCALES) * len(SEEDS),
            "selected_candidate": gates["selected_candidate"], "fresh_solver_calls": 0}


def assemble_existing(output: Path) -> dict:
    """Recover a summary from branches that finished before aggregation failed."""
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("Training snapshot changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    rows = {"protected_state_reference": []}
    for seed in SEEDS:
        destination = output / "protected_state_reference" / f"s{seed}"
        saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
        replay = _validation(_source_path(seed), validation_arrays, VALIDATION_CASE_IDS)
        if not _records_close(saved, replay):
            raise ValueError(f"Control validation replay mismatch for seed {seed}")
        rows["protected_state_reference"].append({"validation": replay, "base": replay["base"]})
    branch_summaries = {}
    for candidate, scale in ADAPTER_SCALES.items():
        rows[candidate] = []
        for seed in SEEDS:
            destination = output / candidate / f"s{seed}"
            saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
            replay = _validation(destination / "model.pt", validation_arrays, VALIDATION_CASE_IDS)
            if not _records_close(saved, replay):
                raise ValueError(f"Adapter validation replay mismatch: {candidate}/s{seed}")
            invariance = _source_invariance(_source_path(seed), destination / "model.pt", validation_arrays)
            recorded_invariance = json.loads((destination / "invariance.json").read_text(encoding="utf-8"))
            if invariance != recorded_invariance:
                raise ValueError(f"Adapter invariance replay mismatch: {candidate}/s{seed}")
            rows[candidate].append({"validation": replay, "base": replay["base"], "invariance": invariance})
            run_summary = json.loads((destination / "run_summary.json").read_text(encoding="utf-8"))
            branch_summaries[f"{candidate}/s{seed}"] = {
                "training_seconds": run_summary["training_seconds"],
                "trainable_parameters": run_summary["trainable_parameters"],
                "history_final_loss": json.loads((destination / "history.json").read_text(encoding="utf-8"))[-1]["loss"],
            }
    protocol["status"] = "recovered_after_aggregation_repair"
    protocol["recovered_from_partial_directory"] = True
    protocol["recovery_reused_completed_training"] = True
    protocol["source_code_sha256"] = {"examples/hro_htf_stage4_frozen_adapter_screen.py": sha(Path(__file__))}
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    aggregate = _aggregate(rows)
    gates = _gate(aggregate)
    summary = {
        "status": "completed_hro_htf_stage4_frozen_adapter_screen",
        "fresh_training_calls": 0,
        "recovered_training_branches": len(ADAPTER_SCALES) * len(SEEDS),
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "aggregate": aggregate,
        "gates": gates,
        "branch_summaries": branch_summaries,
        "recovery": "summary assembled from completed r4 checkpoints after a gate-aggregation code repair",
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {"status": summary["status"], "selected_candidate": gates["selected_candidate"],
            "fresh_training_calls": 0, "recovered_training_branches": summary["recovered_training_branches"],
            "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--assemble-existing", action="store_true")
    args = parser.parse_args()
    if args.verify_only and args.assemble_existing:
        parser.error("--verify-only and --assemble-existing are mutually exclusive")
    result = verify(args.output) if args.verify_only else assemble_existing(args.output) if args.assemble_existing else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

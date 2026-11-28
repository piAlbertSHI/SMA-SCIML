"""Localize c3s4 HTF objective conflicts at saved HRO checkpoints.

This is a checkpoint-only historical diagnostic.  It compares the composite
source, matched continuation control, and matched early-outer HTF checkpoints
on the fixed three-cycle c3s4 cohort.  Autograd is used only to measure local
objective alignment and parameter movement.  No optimizer update, candidate
selection, or physical-solver call is performed.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audit_hro_late_sma_gradient_conflict import (
    _compare,
    _gradient_vector,
    _loss,
    _parameter_segments,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, data, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


EXPERIMENT_NAME = "hro_c3s4_htf_gradient_localization_20261128_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT_NAME
SEEDS = (20261121, 20261122, 20261123)
RUNS = {
    "composite_source": ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010",
    "matched_continuation_control": ROOT / "evidence/local_studies/hro_htf_early_outer_matched_20261128_r6/matched_continuation_control",
    "matched_early_outer_htf": ROOT / "evidence/local_studies/hro_htf_early_outer_matched_20261128_r6/matched_early_outer_htf_projection_005",
}
TIME_INDICES = np.arange(50, dtype=int)
POSITION_INDICES = np.arange(101, dtype=int)


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _fixed_three_cycle_rows(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    fixed = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    rows = np.flatnonzero(
        np.isin(d["field_case_index"], fixed)
        & (d["field_cycle"] == 3)
        & (d["field_stage"] == 4)
    )
    if len(fixed) != 2 or len(rows) != 2:
        raise ValueError("Historical fixed three-cycle cohort changed")
    if d["field_case_index"][rows].tolist() != fixed.tolist():
        raise ValueError("c3s4 field row order is not aligned with fixed cases")
    return fixed, rows


def _objective_values(model, d: dict[str, np.ndarray], fixed: np.ndarray,
                      rows: np.ndarray, fit_arrays: dict[str, torch.Tensor],
                      fit_case_ids: list[str], settings: dict) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    initial = torch.from_numpy(d["initial"][fixed])
    control = torch.from_numpy(d["control"][fixed])
    prediction = model(initial, control, 3, times=times, positions=positions)
    field_index = prediction["field_keys"].index((3, 4))
    predicted_htf = prediction["fields"][:, field_index, 1]
    truth_htf = torch.from_numpy(d["field_truth"][rows, 1])
    scaled_error = (predicted_htf - truth_htf) / model.decoder.field_scale[1]
    time_values = times.detach().numpy()
    position_values = positions.detach().numpy()
    early = torch.as_tensor((time_values >= 1.0 / 49.0) & (time_values <= 0.20))
    mid = torch.as_tensor((time_values > 0.20) & (time_values <= 0.60))
    late = torch.as_tensor(time_values >= 0.60)
    outer = torch.as_tensor(position_values >= 0.80)
    material_masks = {
        "recA": torch.as_tensor([_material(str(d["case_ids"][i])) == "recA" for i in fixed]),
        "recAS": torch.as_tensor([_material(str(d["case_ids"][i])) == "recAS" for i in fixed]),
    }
    historical = {
        "c3s4_htf_future": scaled_error[:, 1:, :].square().mean(),
        "c3s4_htf_entry": scaled_error[:, 0, :].square().mean(),
        "c3s4_htf_early_outer": scaled_error[:, early, :][:, :, outer].square().mean(),
        "c3s4_htf_mid_all": scaled_error[:, mid, :].square().mean(),
        "c3s4_htf_late_all": scaled_error[:, late, :].square().mean(),
    }
    for material, mask in material_masks.items():
        if int(mask.sum()) != 1:
            raise ValueError(f"Expected one fixed c3s4 case for {material}")
        material_error = scaled_error[mask]
        historical[f"c3s4_{material}_htf_future"] = material_error[:, 1:, :].square().mean()
        historical[f"c3s4_{material}_htf_entry"] = material_error[:, 0, :].square().mean()
        historical[f"c3s4_{material}_htf_early_outer"] = material_error[:, early, :][:, :, outer].square().mean()

    fit_times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    fit_positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    fit_material_features = None
    needs_material = bool(
        model.config.material_context or model.config.material_stage4_residual_head
    )
    if needs_material:
        fit_material_features = torch.tensor([
            [0.0, 1.0] if _material(case_id) == "recAS" else [1.0, 0.0]
            for case_id in fit_case_ids
        ], dtype=torch.float64)
    fit_prediction = model(
        fit_arrays["initial"], fit_arrays["control"], 2,
        times=fit_times, positions=fit_positions,
        material_features=fit_material_features,
    )
    fit_loss = _loss(
        fit_prediction, fit_arrays["states"], fit_arrays["fields"], model,
        fit_times, fit_positions, settings,
    )
    fit_objectives = {
        "fit_base_joint": fit_loss["total"],
        "fit_state": fit_loss["state"],
        "fit_field": fit_loss["total"] - fit_loss["state"],
    }
    return historical, fit_objectives


def _analyze_checkpoint(model_path: Path, run_name: str, seed: int,
                        d: dict[str, np.ndarray], fixed: np.ndarray,
                        rows: np.ndarray, fit_arrays: dict[str, torch.Tensor],
                        fit_case_ids: list[str], settings: dict,
                        source_model_path: Path) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    model.eval()
    named_parameters = [
        (name, parameter) for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_parameters:
        raise ValueError("Checkpoint has no trainable parameters")
    _, parameters = zip(*named_parameters)
    segments = _parameter_segments(named_parameters)
    historical, fit_objectives = _objective_values(
        model, d, fixed, rows, fit_arrays, fit_case_ids, settings,
    )
    objectives = {**fit_objectives, **historical}
    gradients = {}
    items = list(objectives.items())
    for index, (name, objective) in enumerate(items):
        gradients[name] = _gradient_vector(
            objective, parameters, retain_graph=index < len(items) - 1,
        )
    relation_pairs = {
        "fit_base_vs_c3s4_future": ("fit_base_joint", "c3s4_htf_future"),
        "fit_base_vs_c3s4_entry": ("fit_base_joint", "c3s4_htf_entry"),
        "c3s4_entry_vs_future": ("c3s4_htf_entry", "c3s4_htf_future"),
        "c3s4_early_outer_vs_future": ("c3s4_htf_early_outer", "c3s4_htf_future"),
        "c3s4_mid_vs_future": ("c3s4_htf_mid_all", "c3s4_htf_future"),
        "c3s4_recA_future_vs_recAS_future": (
            "c3s4_recA_htf_future", "c3s4_recAS_htf_future",
        ),
    }
    relations = {
        name: _compare(gradients[left], gradients[right], segments)
        for name, (left, right) in relation_pairs.items()
    }

    source = HierarchicalStateOperator.load(source_model_path)
    source_parameters = dict(source.named_parameters())
    source_by_module = {module: {"delta_l2": 0.0, "source_l2": 0.0}
                        for module in segments}
    for name, parameter in model.named_parameters():
        if name not in source_parameters:
            raise ValueError(f"Parameter missing from source checkpoint: {name}")
        module = name.split(".", 1)[0]
        difference = parameter.detach() - source_parameters[name].detach()
        source_by_module[module]["delta_l2"] += float(torch.sum(difference.square()))
        source_by_module[module]["source_l2"] += float(torch.sum(source_parameters[name].detach().square()))
    parameter_delta = {
        module: {
            "delta_l2": float(values["delta_l2"] ** 0.5),
            "source_l2": float(values["source_l2"] ** 0.5),
            "relative_delta": float(values["delta_l2"] ** 0.5 / max(values["source_l2"] ** 0.5, np.finfo(float).eps)),
        }
        for module, values in source_by_module.items()
    }
    return {
        "run": run_name,
        "seed": int(seed),
        "checkpoint_sha256": sha(model_path),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in parameters)),
        "query": {
            "time_indices": TIME_INDICES.tolist(),
            "position_indices": POSITION_INDICES.tolist(),
            "c3s4_stage": 4,
            "c3s4_cycle": 3,
            "htf_channel": 1,
            "early_interval": [1.0 / 49.0, 0.20],
            "mid_interval": [0.20, 0.60],
            "outer_interval": [0.80, 1.00],
        },
        "losses": {name: float(value.detach()) for name, value in objectives.items()},
        "gradient_l2": {
            name: float(torch.linalg.vector_norm(value))
            for name, value in gradients.items()
        },
        "relations": relations,
        "parameter_delta_from_composite_source": parameter_delta,
    }


def _aggregate(rows: list[dict]) -> dict:
    result = {}
    for run_name in RUNS:
        selected = [row for row in rows if row["run"] == run_name]
        if len(selected) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} rows for {run_name}")
        result[run_name] = {"seeds": list(SEEDS), "relations": {}, "parameter_delta": {}}
        for relation in selected[0]["relations"]:
            entries = [row["relations"][relation] for row in selected]
            values = [entry["overall"]["cosine"] for entry in entries]
            valid = [value for value in values if value is not None]
            modules = {}
            for module in entries[0]["by_module"]:
                module_values = [entry["by_module"][module]["cosine"] for entry in entries]
                module_valid = [value for value in module_values if value is not None]
                modules[module] = {
                    "values": module_values,
                    "mean": float(np.mean(module_valid)) if module_valid else None,
                    "negative_seed_count": sum(value < 0.0 for value in module_valid),
                }
            result[run_name]["relations"][relation] = {
                "values": values,
                "mean": float(np.mean(valid)) if valid else None,
                "sd": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                "negative_seed_count": sum(value < 0.0 for value in valid),
                "by_module": modules,
            }
        for module in selected[0]["parameter_delta_from_composite_source"]:
            result[run_name]["parameter_delta"][module] = {}
            for metric in ("delta_l2", "source_l2", "relative_delta"):
                values = [row["parameter_delta_from_composite_source"][module][metric] for row in selected]
                result[run_name]["parameter_delta"][module][metric] = {
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "values": values,
                }
    return result


def _validate_inputs() -> dict:
    d, provenance = data()
    fixed, rows = _fixed_three_cycle_rows(d)
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training and validation split changed")
    source_protocol_path = RUNS["composite_source"].parent / "protocol.json"
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    if source_protocol.get("experiment") != "hro_composite_late_field_screen_20261127_r1":
        raise ValueError("Unexpected composite source protocol")
    if source_protocol.get("sealed_test_cases_opened") is not False:
        raise ValueError("Composite source was not sealed-test isolated")
    if source_protocol.get("fresh_solver_calls") != 0:
        raise ValueError("Composite source records physical solver calls")
    for run_name, root in RUNS.items():
        for seed in SEEDS:
            checkpoint = root / f"s{seed}" / "model.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
    return {
        "data": d,
        "provenance": provenance,
        "fixed": fixed,
        "rows": rows,
        "fit_arrays": _case_subset(arrays, all_ids, FIT_CASE_IDS),
        "fit_case_ids": list(FIT_CASE_IDS),
        "data_hashes": hashes,
        "source_protocol": source_protocol,
        "source_protocol_sha256": sha(source_protocol_path),
    }


def _compute_analysis(inputs: dict, protocol: dict) -> dict:
    rows = []
    settings = inputs["source_protocol"]["source_control_settings"]
    with threadpool_limits(limits=1):
        for run_name, root in RUNS.items():
            for seed in SEEDS:
                model_path = root / f"s{seed}" / "model.pt"
                source_model_path = RUNS["composite_source"] / f"s{seed}" / "model.pt"
                rows.append(_analyze_checkpoint(
                    model_path, run_name, seed, inputs["data"], inputs["fixed"],
                    inputs["rows"], inputs["fit_arrays"], inputs["fit_case_ids"],
                    settings, source_model_path,
                ))
    return {
        "status": "completed_hro_c3s4_htf_gradient_localization",
        "rows": rows,
        "aggregate": _aggregate(rows),
        "interpretation_limit": (
            "Cosines and parameter deltas are local checkpoint diagnostics on the fixed "
            "historical c3s4 cohort.  They do not establish causal attribution, unseen "
            "generalization, or a promotion decision."
        ),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "sealed_test_cases_opened": True,
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new c3s4 gradient-localization directory")
    inputs = _validate_inputs()
    output.mkdir(parents=True)
    checkpoint_hashes = {
        run_name: {str(seed): sha(root / f"s{seed}/model.pt") for seed in SEEDS}
        for run_name, root in RUNS.items()
    }
    protocol = {
        "status": "written_before_c3s4_gradient_localization",
        "experiment": EXPERIMENT_NAME,
        "runs": {name: root.relative_to(ROOT).as_posix() for name, root in RUNS.items()},
        "seeds": list(SEEDS),
        "fixed_three_cycle_case_ids": inputs["data"]["case_ids"][inputs["fixed"]].tolist(),
        "c3s4_field_rows": inputs["rows"].tolist(),
        "fit_case_ids": inputs["fit_case_ids"],
        "data_sha256": inputs["data_hashes"],
        "data_provenance_sha256": inputs["provenance"]["snapshot_sha256"],
        "historical_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "source_protocol_sha256": inputs["source_protocol_sha256"],
        "source_checkpoint_sha256": checkpoint_hashes,
        "query_protocol": {
            "time_grid": "50 native normalized snapshots including entry",
            "position_grid": "101 native normalized radial locations",
            "objectives": [
                "fit base joint objective",
                "c3s4 HTF future and entry",
                "c3s4 HTF early-outer, mid, and late windows",
                "c3s4 recA and recAS HTF future, entry, and early-outer",
            ],
        },
        "method": "checkpoint-only autograd and parameter-delta localization; no optimizer, selection, or solver calls",
        "sealed_test_cases_opened": True,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "source_code_sha256": {
            "examples/audit_hro_c3s4_htf_gradient_localization.py": sha(Path(__file__)),
            "examples/audit_hro_late_htf_gradient_conflict.py": sha(ROOT / "examples/audit_hro_late_htf_gradient_conflict.py"),
            "examples/formal_hierarchical.py": sha(ROOT / "examples/formal_hierarchical.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    write(output / "protocol.json", protocol)
    analysis = _compute_analysis(inputs, protocol)
    write(output / "results.json", analysis)
    audit = {
        "status": "completed_hro_c3s4_htf_gradient_localization",
        "protocol_sha256": sha(output / "protocol.json"),
        "results_sha256": sha(output / "results.json"),
        "checkpoint_count": len(RUNS) * len(SEEDS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "sealed_test_cases_opened": True,
    }
    write(output / "audit.json", audit)
    verification = verify(output)
    return {
        "status": verification["status"],
        "checkpoint_count": verification["checkpoint_count"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "selection_recomputed": False,
        "candidate_promoted": False,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if protocol["source_code_sha256"]["examples/audit_hro_c3s4_htf_gradient_localization.py"] != sha(Path(__file__)):
        raise ValueError("Gradient-localization implementation changed")
    if sha(output / "protocol.json") != audit["protocol_sha256"]:
        raise ValueError("Gradient-localization protocol hash mismatch")
    if sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("Gradient-localization result hash mismatch")
    inputs = _validate_inputs()
    if inputs["source_protocol_sha256"] != protocol["source_protocol_sha256"]:
        raise ValueError("Composite source protocol changed")
    if inputs["data_hashes"] != protocol["data_sha256"]:
        raise ValueError("Training snapshot changed")
    if inputs["provenance"]["snapshot_sha256"] != protocol["data_provenance_sha256"]:
        raise ValueError("Historical provenance changed")
    if sha(ROOT / "data/historical12_state.npz") != protocol["historical_snapshot_sha256"]:
        raise ValueError("Historical data snapshot changed")
    if protocol["sealed_test_cases_opened"] is not True or protocol["selection_recomputed"] is not False:
        raise ValueError("Unexpected historical selection boundary")
    current_hashes = {
        run_name: {str(seed): sha(root / f"s{seed}/model.pt") for seed in SEEDS}
        for run_name, root in RUNS.items()
    }
    if current_hashes != protocol["source_checkpoint_sha256"]:
        raise ValueError("Checkpoint changed")
    replay = _compute_analysis(inputs, protocol)
    if replay != saved:
        raise ValueError("Gradient-localization results did not reproduce exactly")
    return {
        "status": "verified_hro_c3s4_htf_gradient_localization",
        "checkpoint_count": audit["checkpoint_count"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "sealed_test_cases_opened": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

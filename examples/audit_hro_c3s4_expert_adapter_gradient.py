"""Audit c3s4 HTF objective alignment in the material-expert stage-4 heads.

This checkpoint-only diagnostic evaluates the two saved material-expert
stage-4 adapter branches on the fixed historical c3s4 cohort.  Only the
expert heads are left trainable while autograd measures local alignment among
the fit, entry, early-outer, mid-time, future and material-specific
objectives.  No optimizer update, selection step, or physical-solver call is
performed.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audit_hro_c3s4_htf_gradient_localization import (
    _fixed_three_cycle_rows,
    _loss,
)
from .audit_hro_late_sma_gradient_conflict import (
    _compare,
    _gradient_vector,
    _parameter_segments,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, data, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


EXPERIMENT_NAME = "hro_c3s4_expert_adapter_gradient_20261129_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT_NAME
SEEDS = (20261121, 20261122, 20261123)
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_htf_stage4_material_expert_adapter_20261129_r1"
RUNS = {
    "material_expert_scale_010": SOURCE_ROOT / "material_expert_stage4_htf_adapter_scale_010",
    "material_expert_scale_020": SOURCE_ROOT / "material_expert_stage4_htf_adapter_scale_020",
}
EXPERT_PREFIX = "decoder.material_fluid_stage_expert_residual_outputs.1."


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _material_features(case_ids: list[str]) -> torch.Tensor:
    return torch.tensor(
        [
            [0.0, 1.0] if _material(case_id) == "recAS" else [1.0, 0.0]
            for case_id in case_ids
        ],
        dtype=torch.float64,
    )


def _model_path(run_name: str, seed: int) -> Path:
    path = RUNS[run_name] / f"s{seed}" / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _objective_values(
    model: HierarchicalStateOperator,
    historical_data: dict[str, np.ndarray],
    fixed: np.ndarray,
    rows: np.ndarray,
    fit_arrays: dict[str, torch.Tensor],
    fit_case_ids: list[str],
    settings: dict,
) -> dict[str, torch.Tensor]:
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    initial = torch.from_numpy(historical_data["initial"][fixed])
    control = torch.from_numpy(historical_data["control"][fixed])
    material_features = _material_features(
        [str(historical_data["case_ids"][index]) for index in fixed]
    )
    prediction = model(
        initial,
        control,
        3,
        times=times,
        positions=positions,
        material_features=material_features,
    )
    field_index = prediction["field_keys"].index((3, 4))
    predicted_htf = prediction["fields"][:, field_index, 1]
    truth_htf = torch.from_numpy(historical_data["field_truth"][rows, 1])
    scaled_error = (predicted_htf - truth_htf) / model.decoder.field_scale[1]
    time_values = times.detach().numpy()
    position_values = positions.detach().numpy()
    early = torch.as_tensor((time_values >= 1.0 / 49.0) & (time_values <= 0.20))
    mid = torch.as_tensor((time_values > 0.20) & (time_values <= 0.60))
    late = torch.as_tensor(time_values >= 0.60)
    outer = torch.as_tensor(position_values >= 0.80)
    material_masks = {
        "recA": torch.as_tensor(
            [_material(str(historical_data["case_ids"][index])) == "recA" for index in fixed]
        ),
        "recAS": torch.as_tensor(
            [_material(str(historical_data["case_ids"][index])) == "recAS" for index in fixed]
        ),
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
        historical[f"c3s4_{material}_htf_early_outer"] = (
            material_error[:, early, :][:, :, outer].square().mean()
        )

    fit_prediction = model(
        fit_arrays["initial"],
        fit_arrays["control"],
        2,
        times=times,
        positions=positions,
        material_features=_material_features(fit_case_ids),
    )
    fit_loss = _loss(
        fit_prediction,
        fit_arrays["states"],
        fit_arrays["fields"],
        model,
        times,
        positions,
        settings,
    )
    historical.update(
        {
            "fit_base_joint": fit_loss["total"],
            "fit_state": fit_loss["state"],
            "fit_field": fit_loss["total"] - fit_loss["state"],
        }
    )
    return historical


def _analyze_checkpoint(
    model_path: Path,
    run_name: str,
    seed: int,
    historical_data: dict[str, np.ndarray],
    fixed: np.ndarray,
    rows: np.ndarray,
    fit_arrays: dict[str, torch.Tensor],
    fit_case_ids: list[str],
    settings: dict,
) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    model.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(EXPERT_PREFIX)
    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_parameters:
        raise ValueError(f"No expert parameters found in {model_path}")
    _, parameters = zip(*named_parameters)
    segments = _parameter_segments(named_parameters)
    objectives = _objective_values(
        model,
        historical_data,
        fixed,
        rows,
        fit_arrays,
        fit_case_ids,
        settings,
    )
    gradients = {}
    items = list(objectives.items())
    for index, (name, objective) in enumerate(items):
        if objective.requires_grad:
            gradients[name] = _gradient_vector(
                objective,
                parameters,
                retain_graph=index < len(items) - 1,
            )
        else:
            gradients[name] = torch.zeros(
                sum(parameter.numel() for parameter in parameters),
                dtype=parameters[0].dtype,
                device=parameters[0].device,
            )
    relation_pairs = {
        "fit_base_vs_c3s4_future": ("fit_base_joint", "c3s4_htf_future"),
        "fit_base_vs_c3s4_entry": ("fit_base_joint", "c3s4_htf_entry"),
        "c3s4_entry_vs_future": ("c3s4_htf_entry", "c3s4_htf_future"),
        "c3s4_early_outer_vs_future": (
            "c3s4_htf_early_outer",
            "c3s4_htf_future",
        ),
        "c3s4_mid_vs_future": ("c3s4_htf_mid_all", "c3s4_htf_future"),
        "c3s4_recA_future_vs_recAS_future": (
            "c3s4_recA_htf_future",
            "c3s4_recAS_htf_future",
        ),
    }
    relations = {
        name: _compare(gradients[left], gradients[right], segments)
        for name, (left, right) in relation_pairs.items()
    }
    expert_norms = {}
    for name, parameter in named_parameters:
        expert_norms[name] = float(torch.linalg.vector_norm(parameter.detach()))
    return {
        "run": run_name,
        "seed": int(seed),
        "checkpoint_sha256": sha(model_path),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in parameters)),
        "losses": {name: float(value.detach()) for name, value in objectives.items()},
        "gradient_l2": {
            name: float(torch.linalg.vector_norm(value))
            for name, value in gradients.items()
        },
        "relations": relations,
        "expert_parameter_l2": expert_norms,
    }


def _aggregate(rows: list[dict]) -> dict:
    aggregate = {}
    for run_name in RUNS:
        selected = [row for row in rows if row["run"] == run_name]
        if len(selected) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} rows for {run_name}")
        aggregate[run_name] = {"seeds": list(SEEDS), "relations": {}, "expert_parameter_l2": {}}
        for relation in selected[0]["relations"]:
            entries = [row["relations"][relation] for row in selected]
            values = [entry["overall"]["cosine"] for entry in entries]
            valid = [value for value in values if value is not None]
            aggregate[run_name]["relations"][relation] = {
                "values": values,
                "mean": float(np.mean(valid)) if valid else None,
                "sd": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                "negative_seed_count": sum(value < 0.0 for value in valid),
            }
        for name in selected[0]["expert_parameter_l2"]:
            values = [row["expert_parameter_l2"][name] for row in selected]
            aggregate[run_name]["expert_parameter_l2"][name] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "values": values,
            }
    return aggregate


def _validate_inputs() -> dict:
    historical_data, provenance = data()
    fixed, rows = _fixed_three_cycle_rows(historical_data)
    arrays, all_ids, data_hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training and validation split changed")
    source_protocol_path = SOURCE_ROOT / "protocol.json"
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    if source_protocol.get("experiment") != "hro_htf_stage4_material_expert_adapter_20261129_r1":
        raise ValueError("Unexpected expert-adapter protocol")
    if source_protocol.get("sealed_test_cases_opened") is not False:
        raise ValueError("Expert-adapter screen opened sealed cases")
    if source_protocol.get("fresh_solver_calls") != 0:
        raise ValueError("Expert-adapter screen records physical solver calls")
    for run_name in RUNS:
        for seed in SEEDS:
            _model_path(run_name, seed)
    return {
        "historical_data": historical_data,
        "provenance": provenance,
        "fixed": fixed,
        "rows": rows,
        "fit_arrays": _case_subset(arrays, all_ids, FIT_CASE_IDS),
        "fit_case_ids": list(FIT_CASE_IDS),
        "data_hashes": data_hashes,
        "source_protocol": source_protocol,
        "source_protocol_sha256": sha(source_protocol_path),
    }


def _compute_analysis(inputs: dict, settings: dict) -> dict:
    rows = []
    with threadpool_limits(limits=1):
        for run_name in RUNS:
            for seed in SEEDS:
                rows.append(
                    _analyze_checkpoint(
                        _model_path(run_name, seed),
                        run_name,
                        seed,
                        inputs["historical_data"],
                        inputs["fixed"],
                        inputs["rows"],
                        inputs["fit_arrays"],
                        inputs["fit_case_ids"],
                        settings,
                    )
                )
    return {
        "status": "completed_hro_c3s4_expert_adapter_gradient",
        "rows": rows,
        "aggregate": _aggregate(rows),
        "interpretation_limit": (
            "Cosines and expert-head norms are local checkpoint diagnostics on the fixed "
            "historical c3s4 cohort. They do not establish causal attribution, unseen "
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
        raise FileExistsError("Use a new c3s4 expert-gradient directory")
    inputs = _validate_inputs()
    source_protocol = inputs["source_protocol"]
    settings = json.loads(
        (ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/protocol.json").read_text(
            encoding="utf-8"
        )
    )["source_control_settings"]
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_c3s4_expert_adapter_gradient",
        "experiment": EXPERIMENT_NAME,
        "source_root": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "runs": {name: path.relative_to(ROOT).as_posix() for name, path in RUNS.items()},
        "seeds": list(SEEDS),
        "fixed_three_cycle_case_ids": inputs["historical_data"]["case_ids"][inputs["fixed"]].tolist(),
        "c3s4_field_rows": inputs["rows"].tolist(),
        "fit_case_ids": inputs["fit_case_ids"],
        "validation_case_ids_used": [],
        "data_sha256": inputs["data_hashes"],
        "data_provenance_sha256": inputs["provenance"]["snapshot_sha256"],
        "historical_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "source_protocol_sha256": inputs["source_protocol_sha256"],
        "checkpoint_sha256": {
            run_name: {str(seed): sha(_model_path(run_name, seed)) for seed in SEEDS}
            for run_name in RUNS
        },
        "query_protocol": {
            "time_grid": "50 native normalized snapshots including entry",
            "position_grid": "101 native normalized radial locations",
            "c3s4_stage": 4,
            "c3s4_cycle": 3,
            "htf_channel": 1,
            "early_interval": [1.0 / 49.0, 0.20],
            "mid_interval": [0.20, 0.60],
            "late_interval": [0.60, 1.00],
            "outer_interval": [0.80, 1.00],
            "trainable_scope": EXPERT_PREFIX,
        },
        "method": "checkpoint-only autograd and expert-head norm localization; no optimizer, selection, or solver calls",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "source_code_sha256": {
            "examples/audit_hro_c3s4_expert_adapter_gradient.py": sha(Path(__file__)),
            "examples/audit_hro_c3s4_htf_gradient_localization.py": sha(
                ROOT / "examples/audit_hro_c3s4_htf_gradient_localization.py"
            ),
            "SciML/models/v13/hierarchical_operator.py": sha(
                ROOT / "SciML/models/v13/hierarchical_operator.py"
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "interpretation_limit": (
            "This historical c3s4 audit is post-selection and cannot promote a branch "
            "or establish independent material generalization."
        ),
    }
    write(output / "protocol.json", protocol)
    analysis = _compute_analysis(inputs, settings)
    write(output / "results.json", analysis)
    audit = {
        "status": analysis["status"],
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
    return verify(output)


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if protocol["source_code_sha256"]["examples/audit_hro_c3s4_expert_adapter_gradient.py"] != sha(Path(__file__)):
        raise ValueError("Expert-gradient implementation changed")
    if sha(output / "protocol.json") != audit["protocol_sha256"]:
        raise ValueError("Expert-gradient protocol hash mismatch")
    if sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("Expert-gradient result hash mismatch")
    inputs = _validate_inputs()
    if inputs["data_hashes"] != protocol["data_sha256"]:
        raise ValueError("Training snapshot changed")
    if inputs["provenance"]["snapshot_sha256"] != protocol["data_provenance_sha256"]:
        raise ValueError("Historical provenance changed")
    if sha(ROOT / "data/historical12_state.npz") != protocol["historical_snapshot_sha256"]:
        raise ValueError("Historical snapshot changed")
    current_hashes = {
        run_name: {str(seed): sha(_model_path(run_name, seed)) for seed in SEEDS}
        for run_name in RUNS
    }
    if current_hashes != protocol["checkpoint_sha256"]:
        raise ValueError("Expert checkpoint changed")
    settings = json.loads(
        (ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/protocol.json").read_text(
            encoding="utf-8"
        )
    )["source_control_settings"]
    replay = _compute_analysis(inputs, settings)
    if replay != saved:
        raise ValueError("Expert-gradient results did not reproduce exactly")
    return {
        "status": "verified_hro_c3s4_expert_adapter_gradient",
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

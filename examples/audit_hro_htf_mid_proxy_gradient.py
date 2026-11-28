"""Measure alignment of the proposed c2s4 mid-time HTF proxy.

The audit evaluates only the six fitting cases at saved composite checkpoints.
It uses checkpoint-only autograd to compare the proposed all-radius mid-time
HTF objective with the joint, entry, material, and full-future objectives.  No
optimizer update, validation/test score, or physical-solver call is performed.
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
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


EXPERIMENT_NAME = "hro_htf_mid_proxy_gradient_20261128_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT_NAME
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
SOURCE_CANDIDATE = "composite_projection_010"
SEEDS = (20261121, 20261122, 20261123)


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _source_protocol() -> tuple[dict, Path]:
    path = SOURCE_ROOT / "protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("experiment") != "hro_composite_late_field_screen_20261127_r1":
        raise ValueError("Unexpected composite source experiment")
    if SOURCE_CANDIDATE not in protocol.get("candidates", {}):
        raise ValueError("Composite source candidate is missing")
    if tuple(protocol.get("seeds", ())) != SEEDS:
        raise ValueError("Composite source seed set changed")
    if protocol.get("sealed_test_cases_opened") is not False:
        raise ValueError("Composite source opened historical test cases")
    if protocol.get("fresh_solver_calls") != 0:
        raise ValueError("Composite source records physical solver calls")
    return protocol, path


def _source_model(seed: int) -> Path:
    path = SOURCE_ROOT / SOURCE_CANDIDATE / f"s{seed}" / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _analyze_checkpoint(model_path: Path, seed: int, arrays: dict[str, torch.Tensor],
                        case_ids: list[str], settings: dict) -> dict:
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
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    material_features = None
    if model.config.material_context or model.config.material_stage4_residual_head:
        material_features = torch.tensor([
            [0.0, 1.0] if _material(case_id) == "recAS" else [1.0, 0.0]
            for case_id in case_ids
        ], dtype=torch.float64)
    prediction = model(
        arrays["initial"], arrays["control"], 2,
        times=times, positions=positions, material_features=material_features,
    )
    if prediction["field_keys"] != [(1, 2), (1, 4), (2, 2), (2, 4)]:
        raise ValueError("Unexpected training field order")
    base_loss = _loss(
        prediction, arrays["states"], arrays["fields"], model,
        times, positions, settings,
    )
    selected = prediction["fields"][:, 3, 1]
    truth = arrays["fields"][:, 3, 1]
    scaled_error = (selected - truth) / model.decoder.field_scale[1]
    time_values = times.detach().numpy()
    position_values = positions.detach().numpy()
    mid = torch.as_tensor((time_values > 0.20) & (time_values <= 0.60))
    future = torch.as_tensor(time_values > 0.0)
    early = torch.as_tensor((time_values >= 1.0 / 49.0) & (time_values <= 0.20))
    outer = torch.as_tensor(position_values >= 0.80)
    material_masks = {
        "recA": torch.as_tensor([_material(case_id) == "recA" for case_id in case_ids]),
        "recAS": torch.as_tensor([_material(case_id) == "recAS" for case_id in case_ids]),
    }
    entry_scaled = (
        prediction["fields"][:, :, :, 0] - arrays["fields"][:, :, :, 0]
    ) / model.decoder.field_scale[None, None, :, None]
    objectives = {
        "fit_base_joint": base_loss["total"],
        "fit_state": base_loss["state"],
        "fit_field": base_loss["total"] - base_loss["state"],
        "fit_entry_field": entry_scaled.square().mean(),
        "c2s4_mid_htf_all": scaled_error[:, mid, :].square().mean(),
        "c2s4_future_htf_all": scaled_error[:, future, :].square().mean(),
        "c2s4_early_outer_htf": scaled_error[:, early, :][:, :, outer].square().mean(),
    }
    for material, mask in material_masks.items():
        material_error = scaled_error[mask]
        objectives[f"c2s4_{material}_mid_htf"] = material_error[:, mid, :].square().mean()
        objectives[f"c2s4_{material}_future_htf"] = material_error[:, future, :].square().mean()
    gradients = {}
    items = list(objectives.items())
    for index, (name, objective) in enumerate(items):
        gradients[name] = _gradient_vector(
            objective, parameters, retain_graph=index < len(items) - 1,
        )
    relation_pairs = {
        "base_vs_mid": ("fit_base_joint", "c2s4_mid_htf_all"),
        "entry_vs_mid": ("fit_entry_field", "c2s4_mid_htf_all"),
        "field_vs_mid": ("fit_field", "c2s4_mid_htf_all"),
        "mid_vs_future": ("c2s4_mid_htf_all", "c2s4_future_htf_all"),
        "early_outer_vs_mid": ("c2s4_early_outer_htf", "c2s4_mid_htf_all"),
        "recA_mid_vs_recAS_mid": ("c2s4_recA_mid_htf", "c2s4_recAS_mid_htf"),
    }
    return {
        "seed": int(seed),
        "checkpoint_sha256": sha(model_path),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in parameters)),
        "query": {
            "time_grid": "50 native normalized snapshots",
            "position_grid": "101 native normalized radial locations",
            "field_key": "c2s4",
            "channel": "HTF",
            "mid_interval": [0.20, 0.60],
            "early_interval": [1.0 / 49.0, 0.20],
            "outer_interval": [0.80, 1.00],
        },
        "losses": {name: float(value.detach()) for name, value in objectives.items()},
        "gradient_l2": {
            name: float(torch.linalg.vector_norm(value))
            for name, value in gradients.items()
        },
        "relations": {
            name: _compare(gradients[left], gradients[right], segments)
            for name, (left, right) in relation_pairs.items()
        },
    }


def _aggregate(rows: list[dict]) -> dict:
    result = {"seeds": list(SEEDS), "relations": {}}
    for relation in rows[0]["relations"]:
        entries = [row["relations"][relation] for row in rows]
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
        result["relations"][relation] = {
            "values": values,
            "mean": float(np.mean(valid)) if valid else None,
            "sd": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
            "negative_seed_count": sum(value < 0.0 for value in valid),
            "by_module": modules,
        }
    return result


def _validate_inputs() -> dict:
    source_protocol, source_protocol_path = _source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training split changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    checkpoint_hashes = {
        str(seed): sha(_source_model(seed)) for seed in SEEDS
    }
    return {
        "source_protocol": source_protocol,
        "source_protocol_path": source_protocol_path,
        "fit_arrays": fit_arrays,
        "fit_case_ids": list(FIT_CASE_IDS),
        "data_hashes": hashes,
        "checkpoint_hashes": checkpoint_hashes,
    }


def _compute_analysis(inputs: dict) -> dict:
    rows = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            rows.append(_analyze_checkpoint(
                _source_model(seed), seed, inputs["fit_arrays"],
                inputs["fit_case_ids"], inputs["source_protocol"]["source_control_settings"],
            ))
    return {
        "status": "completed_hro_htf_mid_proxy_gradient",
        "rows": rows,
        "aggregate": _aggregate(rows),
        "interpretation_limit": (
            "Cosines are local checkpoint diagnostics on the six fitting cases. "
            "They guide objective selection and do not establish held-out performance."
        ),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new mid-proxy gradient directory")
    inputs = _validate_inputs()
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_mid_proxy_gradient",
        "experiment": EXPERIMENT_NAME,
        "source_run": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_candidate": SOURCE_CANDIDATE,
        "seeds": list(SEEDS),
        "fit_case_ids": inputs["fit_case_ids"],
        "validation_case_ids_used": [],
        "sealed_test_case_ids_used": [],
        "data_sha256": inputs["data_hashes"],
        "source_protocol_sha256": sha(inputs["source_protocol_path"]),
        "source_checkpoint_sha256": inputs["checkpoint_hashes"],
        "objectives": [
            "fit base joint, state, field, and entry objectives",
            "c2s4 HTF mid-time all-radius objective",
            "c2s4 HTF future and early-outer objectives",
            "recA and recAS c2s4 mid/future objectives",
        ],
        "method": "checkpoint-only autograd with deterministic full-grid queries",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "source_code_sha256": {
            "examples/audit_hro_htf_mid_proxy_gradient.py": sha(Path(__file__)),
            "examples/audit_hro_late_sma_gradient_conflict.py": sha(ROOT / "examples/audit_hro_late_sma_gradient_conflict.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    write(output / "protocol.json", protocol)
    analysis = _compute_analysis(inputs)
    write(output / "results.json", analysis)
    audit = {
        "status": "completed_hro_htf_mid_proxy_gradient",
        "protocol_sha256": sha(output / "protocol.json"),
        "results_sha256": sha(output / "results.json"),
        "checkpoint_count": len(SEEDS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }
    write(output / "audit.json", audit)
    verification = verify(output)
    return verification


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if protocol["source_code_sha256"]["examples/audit_hro_htf_mid_proxy_gradient.py"] != sha(Path(__file__)):
        raise ValueError("Mid-proxy gradient implementation changed")
    if sha(output / "protocol.json") != audit["protocol_sha256"]:
        raise ValueError("Mid-proxy gradient protocol hash mismatch")
    if sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("Mid-proxy gradient result hash mismatch")
    inputs = _validate_inputs()
    if inputs["data_hashes"] != protocol["data_sha256"]:
        raise ValueError("Training data changed")
    if sha(inputs["source_protocol_path"]) != protocol["source_protocol_sha256"]:
        raise ValueError("Source protocol changed")
    if inputs["checkpoint_hashes"] != protocol["source_checkpoint_sha256"]:
        raise ValueError("Source checkpoint changed")
    replay = _compute_analysis(inputs)
    if replay != saved:
        raise ValueError("Mid-proxy gradient results did not reproduce exactly")
    return {
        "status": "verified_hro_htf_mid_proxy_gradient",
        "checkpoint_count": audit["checkpoint_count"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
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

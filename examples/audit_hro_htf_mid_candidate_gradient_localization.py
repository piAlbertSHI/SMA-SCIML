"""Localize HTF mid-time candidate changes at saved HRO checkpoints.

This checkpoint-only audit compares the matched control, material-stratified
continuations, and the composite source checkpoint. It measures objective
gradient alignment on the six fitting cases and parameter movement relative
to the matched control. No optimizer update, validation/test scoring, or
physical-solver call is performed.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import audit_hro_htf_mid_proxy_gradient as proxy
from .audit_hro_late_sma_gradient_conflict import (
    _compare,
    _gradient_vector,
    _parameter_segments,
)
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


EXPERIMENT_NAME = "hro_htf_mid_candidate_gradient_localization_20261129_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT_NAME
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
CONTROL_ROOT = ROOT / "evidence/local_studies/hro_htf_mid_material_stratified_light_20261129_r1"
SEEDS = (20261121, 20261122, 20261123)

CANDIDATES = {
    "composite_source": {
        "root": SOURCE_ROOT,
        "branch": "composite_projection_010",
        "protocol": "protocol.json",
    },
    "matched_control": {
        "root": CONTROL_ROOT,
        "branch": "matched_continuation_control",
        "protocol": "protocol.json",
    },
    "mid_projection_005_material_stratified": {
        "root": ROOT / "evidence/local_studies/hro_htf_mid_material_stratified_20261129_r1",
        "branch": "matched_mid_htf_projection_005_material_stratified",
        "protocol": "protocol.json",
    },
    "mid_projection_002_material_stratified": {
        "root": ROOT / "evidence/local_studies/hro_htf_mid_material_stratified_light_20261129_r1",
        "branch": "matched_mid_htf_projection_002_material_stratified",
        "protocol": "protocol.json",
    },
    "mid_projection_002_recas_mid_protected": {
        "root": ROOT / "evidence/local_studies/hro_htf_mid_material_stratified_recas_mid_protected_20261129_r1",
        "branch": "matched_mid_htf_projection_002_recas_mid_protected",
        "protocol": "protocol.json",
    },
}


def _model_path(candidate: str, seed: int) -> Path:
    spec = CANDIDATES[candidate]
    path = Path(spec["root"]) / spec["branch"] / f"s{seed}" / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _source_protocol() -> tuple[dict, Path]:
    path = SOURCE_ROOT / "protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("candidates", {}).get("composite_projection_010") != 0.1:
        raise ValueError("Unexpected composite source candidate")
    if tuple(protocol.get("seeds", ())) != SEEDS:
        raise ValueError("Composite source seed set changed")
    if protocol.get("sealed_test_cases_opened") is not False:
        raise ValueError("Composite source opened historical test cases")
    if protocol.get("fresh_solver_calls") != 0:
        raise ValueError("Composite source records physical solver calls")
    return protocol, path


def _validate_protocols(source_protocol: dict) -> dict[str, dict]:
    protocols = {}
    expected_hashes = source_protocol["data_sha256"]
    for name, spec in CANDIDATES.items():
        path = Path(spec["root"]) / spec["protocol"]
        protocol = json.loads(path.read_text(encoding="utf-8"))
        if protocol.get("seeds") != list(SEEDS):
            raise ValueError(f"Seed contract changed for {name}")
        if protocol.get("data_sha256") != expected_hashes:
            raise ValueError(f"Training data changed for {name}")
        if protocol.get("sealed_test_cases_opened") is not False:
            raise ValueError(f"Historical test cohort opened for {name}")
        if protocol.get("fresh_solver_calls") != 0:
            raise ValueError(f"Physical solver calls recorded for {name}")
        protocols[name] = {
            "path": path,
            "sha256": sha(path),
            "payload": protocol,
        }
    control_hashes = {
        str(seed): sha(_model_path("matched_control", seed)) for seed in SEEDS
    }
    for candidate in CANDIDATES:
        if candidate in {"matched_control", "composite_source"}:
            continue
        branch_control_root = Path(CANDIDATES[candidate]["root"])
        for seed in SEEDS:
            path = branch_control_root / "matched_continuation_control" / f"s{seed}" / "model.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            if sha(path) != control_hashes[str(seed)]:
                raise ValueError(f"Matched control checkpoint differs for {candidate}, seed {seed}")
    return protocols


def _objective_gradients(model_path: Path, arrays: dict[str, torch.Tensor], settings: dict,
                         case_ids: list[str]) -> tuple[dict, dict, dict]:
    model = HierarchicalStateOperator.load(model_path)
    model.eval()
    if (model.config.decoder_material_fluid_stage_residual_head or
            model.config.decoder_material_fluid_stage_expert_residual_head):
        for name, parameter in model.named_parameters():
            parameter.requires_grad = (
                name.startswith("decoder.material_fluid_stage_residual_outputs.1.") or
                name.startswith("decoder.material_fluid_stage_expert_residual_outputs.1.")
            )
    named_parameters = [
        (name, parameter) for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_parameters:
        raise ValueError(f"Checkpoint has no trainable parameters: {model_path}")
    _, parameters = zip(*named_parameters)
    segments = _parameter_segments(named_parameters)
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    material_features = None
    if (model.config.material_context or model.config.material_stage4_residual_head
            or model.config.decoder_material_fluid_stage_residual_head
            or model.config.decoder_material_fluid_stage_expert_residual_head):
        material_features = torch.tensor([
            [0.0, 1.0] if _material(case_id) == "recAS" else [1.0, 0.0]
            for case_id in case_ids
        ], dtype=torch.float64)
    prediction = model(
        arrays["initial"], arrays["control"], 2,
        times=times, positions=positions, material_features=material_features,
    )
    if prediction["field_keys"] != [(1, 2), (1, 4), (2, 2), (2, 4)]:
        raise ValueError(f"Unexpected decoded field order in {model_path}")
    field_truth = arrays["fields"]
    base_loss = proxy._loss(
        prediction, arrays["states"], field_truth, model, times, positions, settings,
    )
    field_error = (
        prediction["fields"][:, 3, 1] - field_truth[:, 3, 1]
    ) / model.decoder.field_scale[1]
    entry_error = (
        prediction["fields"][:, :, :, 0] - field_truth[:, :, :, 0]
    ) / model.decoder.field_scale[None, None, :, None]
    mid = (times > 0.20) & (times <= 0.60)
    early = (times >= (1.0 / 49.0)) & (times <= 0.20)
    future = times > 0.0
    outer = positions >= 0.80
    masks = {
        "recA": torch.as_tensor([_material(case_id) == "recA" for case_id in case_ids]),
        "recAS": torch.as_tensor([_material(case_id) == "recAS" for case_id in case_ids]),
    }
    objectives = {
        "base_joint": base_loss["total"],
        "state": base_loss["state"],
        "entry_field": entry_error.square().mean(),
        "htf_future_all": field_error[:, future, :].square().mean(),
        "htf_mid_all": field_error[:, mid, :].square().mean(),
        "htf_early_outer_all": field_error[:, early, :][:, :, outer].square().mean(),
        "htf_mid_recA": field_error[masks["recA"]][:, mid, :].square().mean(),
        "htf_mid_recAS": field_error[masks["recAS"]][:, mid, :].square().mean(),
        "htf_future_recAS": field_error[masks["recAS"]][:, future, :].square().mean(),
    }
    gradients = {}
    items = list(objectives.items())
    for index, (name, objective) in enumerate(items):
        if objective.requires_grad:
            gradients[name] = _gradient_vector(
                objective, parameters, retain_graph=index < len(items) - 1,
            )
        else:
            gradients[name] = torch.zeros(
                sum(parameter.numel() for parameter in parameters),
                dtype=parameters[0].dtype,
                device=parameters[0].device,
            )
    relation_pairs = {
        "base_vs_recAS_mid": ("base_joint", "htf_mid_recAS"),
        "entry_vs_recAS_mid": ("entry_field", "htf_mid_recAS"),
        "future_vs_recAS_mid": ("htf_future_all", "htf_mid_recAS"),
        "recA_mid_vs_recAS_mid": ("htf_mid_recA", "htf_mid_recAS"),
        "early_outer_vs_recAS_mid": ("htf_early_outer_all", "htf_mid_recAS"),
    }
    relations = {
        name: _compare(gradients[left], gradients[right], segments)
        for name, (left, right) in relation_pairs.items()
    }
    return (
        {
            name: float(value.detach()) for name, value in objectives.items()
        },
        {
            name: float(torch.linalg.vector_norm(value))
            for name, value in gradients.items()
        },
        relations,
    )


def _parameter_delta(candidate_path: Path, control_path: Path) -> dict:
    candidate = HierarchicalStateOperator.load(candidate_path)
    control = HierarchicalStateOperator.load(control_path)
    control_parameters = dict(control.named_parameters())
    candidate_parameters = dict(candidate.named_parameters())
    if set(candidate_parameters) != set(control_parameters):
        raise ValueError("Checkpoint parameter names differ")
    by_module = {}
    for name, parameter in candidate_parameters.items():
        module = name.split(".", 1)[0]
        delta = parameter.detach() - control_parameters[name].detach()
        by_module.setdefault(module, {"delta_sq": 0.0, "control_sq": 0.0})
        by_module[module]["delta_sq"] += float(delta.square().sum())
        by_module[module]["control_sq"] += float(control_parameters[name].detach().square().sum())
    return {
        module: {
            "delta_l2": float(np.sqrt(values["delta_sq"])),
            "control_l2": float(np.sqrt(values["control_sq"])),
            "relative_delta_l2": float(
                np.sqrt(values["delta_sq"]) / max(np.sqrt(values["control_sq"]), 1e-30)
            ),
        }
        for module, values in by_module.items()
    }


def _analyze(inputs: dict) -> dict:
    rows = []
    control_paths = {seed: _model_path("matched_control", seed) for seed in SEEDS}
    with threadpool_limits(limits=1):
        for candidate in CANDIDATES:
            for seed in SEEDS:
                model_path = _model_path(candidate, seed)
                losses, gradient_l2, relations = _objective_gradients(
                    model_path,
                    inputs["fit_arrays"],
                    inputs["source_protocol"]["source_control_settings"],
                    inputs["fit_case_ids"],
                )
                row = {
                    "candidate": candidate,
                    "seed": int(seed),
                    "model_sha256": sha(model_path),
                    "losses": losses,
                    "gradient_l2": gradient_l2,
                    "relations": relations,
                }
                if candidate != "matched_control":
                    row["parameter_delta_vs_matched_control"] = _parameter_delta(
                        model_path, control_paths[seed],
                    )
                rows.append(row)
    return {
        "status": "completed_hro_htf_mid_candidate_gradient_localization",
        "rows": rows,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "interpretation_limit": (
            "Gradient cosines are local checkpoint diagnostics on fitting cases. "
            "Parameter movement is relative to the matched continuation control. "
            "Neither establishes held-out performance or causality."
        ),
    }


def _validate_inputs() -> dict:
    source_protocol, source_protocol_path = _source_protocol()
    arrays, all_ids, hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("Training split changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    protocols = _validate_protocols(source_protocol)
    checkpoint_hashes = {
        candidate: {str(seed): sha(_model_path(candidate, seed)) for seed in SEEDS}
        for candidate in CANDIDATES
    }
    return {
        "source_protocol": source_protocol,
        "source_protocol_path": source_protocol_path,
        "fit_arrays": fit_arrays,
        "fit_case_ids": list(FIT_CASE_IDS),
        "data_hashes": hashes,
        "protocols": protocols,
        "checkpoint_hashes": checkpoint_hashes,
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new HTF candidate localization directory")
    inputs = _validate_inputs()
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_htf_candidate_localization",
        "experiment": EXPERIMENT_NAME,
        "source_run": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "candidates": {
            name: {
                "root": str(spec["root"].relative_to(ROOT)).replace("\\", "/"),
                "branch": spec["branch"],
            }
            for name, spec in CANDIDATES.items()
        },
        "seeds": list(SEEDS),
        "fit_case_ids": inputs["fit_case_ids"],
        "validation_case_ids_used": [],
        "sealed_test_case_ids_used": [],
        "query": {
            "time_grid": "50 normalized snapshots",
            "position_grid": "101 normalized radial locations",
            "field_key": "c2s4",
            "channel": "HTF",
            "mid_interval": [0.20, 0.60],
            "early_interval": [1.0 / 49.0, 0.20],
            "outer_interval": [0.80, 1.00],
        },
        "method": "checkpoint-only autograd and parameter-delta localization",
        "data_sha256": inputs["data_hashes"],
        "source_protocol_sha256": sha(inputs["source_protocol_path"]),
        "candidate_protocol_sha256": {
            name: value["sha256"] for name, value in inputs["protocols"].items()
        },
        "checkpoint_sha256": inputs["checkpoint_hashes"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "source_code_sha256": {
            "examples/audit_hro_htf_mid_candidate_gradient_localization.py": sha(Path(__file__)),
            "examples/audit_hro_htf_mid_proxy_gradient.py": sha(ROOT / "examples/audit_hro_htf_mid_proxy_gradient.py"),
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
    analysis = _analyze(inputs)
    write(output / "results.json", analysis)
    audit = {
        "status": analysis["status"],
        "protocol_sha256": sha(output / "protocol.json"),
        "results_sha256": sha(output / "results.json"),
        "candidate_count": len(CANDIDATES),
        "checkpoint_count": len(CANDIDATES) * len(SEEDS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }
    write(output / "audit.json", audit)
    return verify(output)


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if protocol["source_code_sha256"]["examples/audit_hro_htf_mid_candidate_gradient_localization.py"] != sha(Path(__file__)):
        raise ValueError("Localization implementation changed")
    if sha(output / "protocol.json") != audit["protocol_sha256"]:
        raise ValueError("Localization protocol hash mismatch")
    if sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("Localization result hash mismatch")
    inputs = _validate_inputs()
    if inputs["data_hashes"] != protocol["data_sha256"]:
        raise ValueError("Training data changed")
    if sha(inputs["source_protocol_path"]) != protocol["source_protocol_sha256"]:
        raise ValueError("Source protocol changed")
    expected_protocols = {
        name: value["sha256"] for name, value in inputs["protocols"].items()
    }
    if expected_protocols != protocol["candidate_protocol_sha256"]:
        raise ValueError("Candidate protocol changed")
    if inputs["checkpoint_hashes"] != protocol["checkpoint_sha256"]:
        raise ValueError("Candidate checkpoint changed")
    replay = _analyze(inputs)
    if replay != saved:
        raise ValueError("Localization results did not reproduce exactly")
    return {
        "status": "verified_hro_htf_mid_candidate_gradient_localization",
        "candidate_count": audit["candidate_count"],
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

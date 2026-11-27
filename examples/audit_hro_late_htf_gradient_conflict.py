"""Measure late-HTF objective alignment at existing HRO checkpoints.

The audit uses fitting cases on a fixed query grid. It performs autograd only,
with no optimizer updates, validation scoring, sealed-test access, or solver
calls. The result is a local diagnostic for choosing the next protected
auxiliary objective.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import audit_hro_late_sma_gradient_conflict as base
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


EXPERIMENT_NAME = base.EXPERIMENT_NAME
SOURCE_RUN = base.SOURCE_RUN
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_late_htf_gradient_conflict_20261127_r1"
SEEDS = base.SEEDS
TIME_INDICES = base.TIME_INDICES
POSITION_INDICES = base.POSITION_INDICES
LATE_START = base.LATE_START


def _analyze_checkpoint(model_path, candidate, seed, settings, arrays, case_ids):
    model = HierarchicalStateOperator.load(model_path)
    model.eval()
    named_parameters = [
        (name, parameter) for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_parameters:
        raise ValueError("Checkpoint has no trainable parameters")
    _, parameters = zip(*named_parameters)
    module_segments = base._parameter_segments(named_parameters)

    time_indices = torch.as_tensor(TIME_INDICES, dtype=torch.long)
    position_indices = torch.as_tensor(POSITION_INDICES, dtype=torch.long)
    times = time_indices.to(torch.float64) / 49.0
    positions = position_indices.to(torch.float64) / 100.0
    field_truth = arrays["fields"].index_select(3, time_indices).index_select(4, position_indices)
    material_features = torch.tensor([
        [0.0, 1.0] if base._material(case_id) == "recAS" else [1.0, 0.0]
        for case_id in case_ids
    ], dtype=torch.float64)
    needs_material = bool(model.config.material_context or model.config.material_stage4_residual_head)
    prediction = model(
        arrays["initial"], arrays["control"], 2,
        times=times,
        positions=positions,
        material_features=material_features if needs_material else None,
    )
    expected_field_keys = [(1, 2), (1, 4), (2, 2), (2, 4)]
    if prediction["field_keys"] != expected_field_keys:
        raise ValueError(f"Unexpected decoded field order: {prediction['field_keys']}")

    loss = base._loss(
        prediction, arrays["states"], field_truth, model, times, positions, settings,
    )
    state_indices = torch.arange(len(case_ids), dtype=torch.long)
    reca_indices = torch.tensor([
        i for i, case_id in enumerate(case_ids) if base._material(case_id) == "recA"
    ], dtype=torch.long)
    recas_indices = torch.tensor([
        i for i, case_id in enumerate(case_ids) if base._material(case_id) == "recAS"
    ], dtype=torch.long)
    if len(reca_indices) != 3 or len(recas_indices) != 3:
        raise ValueError("Expected three fitting cases per material")

    reca_prediction = base._subset(prediction, reca_indices)
    reca_truth = arrays["states"].index_select(0, reca_indices)
    reca_fields = field_truth.index_select(0, reca_indices)
    reca_loss = base._loss(reca_prediction, reca_truth, reca_fields, model, times, positions, settings)
    recas_prediction = base._subset(prediction, recas_indices)
    recas_truth = arrays["states"].index_select(0, recas_indices)
    recas_fields = field_truth.index_select(0, recas_indices)
    recas_loss = base._loss(recas_prediction, recas_truth, recas_fields, model, times, positions, settings)

    late_time_indices = torch.nonzero(times >= LATE_START, as_tuple=True)[0]
    recas_prediction_htf = prediction["fields"].index_select(0, recas_indices)[:, :, 1]
    recas_truth_htf = field_truth.index_select(0, recas_indices)[:, :, 1]
    late_htf_error = (
        recas_prediction_htf.index_select(2, late_time_indices)
        - recas_truth_htf.index_select(2, late_time_indices)
    ) / model.decoder.field_scale[1]
    late_htf = late_htf_error.square().mean()

    entry_scaled = (
        prediction["fields"][:, :, :, 0] - field_truth[:, :, :, 0]
    ) / model.decoder.field_scale[None, None, :, None]
    entry_field = entry_scaled.square().mean()
    objectives = {
        "state_all": loss["state"],
        "field_all": loss["total"] - loss["state"],
        "base_joint_all": loss["total"],
        "field_recA": reca_loss["total"] - reca_loss["state"],
        "field_recAS": recas_loss["total"] - recas_loss["state"],
        "entry_field": entry_field,
        "recAS_late_htf": late_htf,
    }
    gradients = {}
    items = list(objectives.items())
    for index, (name, objective) in enumerate(items):
        gradients[name] = base._gradient_vector(
            objective, parameters, retain_graph=index < len(items) - 1,
        )

    relation_pairs = {
        "base_joint_vs_recAS_late_htf": ("base_joint_all", "recAS_late_htf"),
        "entry_field_vs_recAS_late_htf": ("entry_field", "recAS_late_htf"),
        "state_vs_recAS_late_htf": ("state_all", "recAS_late_htf"),
        "field_all_vs_recAS_late_htf": ("field_all", "recAS_late_htf"),
        "recA_field_vs_recAS_late_htf": ("field_recA", "recAS_late_htf"),
        "recAS_field_vs_recAS_late_htf": ("field_recAS", "recAS_late_htf"),
    }
    relations = {
        name: base._compare(gradients[left], gradients[right], module_segments)
        for name, (left, right) in relation_pairs.items()
    }
    return {
        "candidate": candidate,
        "seed": int(seed),
        "checkpoint_sha256": sha(model_path),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in parameters)),
        "query": {
            "time_indices": TIME_INDICES.tolist(),
            "times": times.tolist(),
            "position_indices": POSITION_INDICES.tolist(),
            "positions": positions.tolist(),
            "late_htf_start": LATE_START,
            "spatial_jitter": False,
        },
        "losses": {name: float(value.detach()) for name, value in objectives.items()},
        "gradient_l2": {
            name: float(torch.linalg.vector_norm(value)) for name, value in gradients.items()
        },
        "relations": relations,
    }


def _aggregate(rows):
    candidates = tuple(base.CANDIDATES)
    result = {}
    for candidate in candidates:
        candidate_rows = [row for row in rows if row["candidate"] == candidate]
        if len(candidate_rows) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} rows for {candidate}")
        result[candidate] = {"seeds": list(SEEDS), "relations": {}}
        relation_names = candidate_rows[0]["relations"]
        for relation in relation_names:
            entries = [row["relations"][relation] for row in candidate_rows]
            overall_values = [entry["overall"]["cosine"] for entry in entries]
            valid = [value for value in overall_values if value is not None]
            modules = {}
            for module in entries[0]["by_module"]:
                values = [entry["by_module"][module]["cosine"] for entry in entries]
                module_valid = [value for value in values if value is not None]
                modules[module] = {
                    "values": values,
                    "mean": float(np.mean(module_valid)) if module_valid else None,
                    "negative_seed_count": sum(value < 0.0 for value in module_valid),
                }
            result[candidate]["relations"][relation] = {
                "values": overall_values,
                "mean": float(np.mean(valid)) if valid else None,
                "sd": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                "negative_seed_count": sum(value < 0.0 for value in valid),
                "by_module": modules,
            }
    return result


def _validate_inputs(source: Path):
    inputs = base._validate_inputs(source)
    return inputs


def _compute_analysis(inputs):
    rows = []
    with threadpool_limits(limits=1):
        for candidate in base.CANDIDATES:
            settings = inputs["source_protocol"]["candidates"][candidate]
            for seed in SEEDS:
                model_path = inputs["source"] / candidate / f"s{seed}" / "model.pt"
                rows.append(_analyze_checkpoint(
                    model_path, candidate, seed, settings, inputs["fit_arrays"], FIT_CASE_IDS,
                ))
    return {
        "status": "completed_hro_late_htf_gradient_conflict_analysis",
        "rows": rows,
        "aggregate": _aggregate(rows),
        "interpretation_limit": (
            "Cosines describe local parameter-gradient alignment at saved checkpoints "
            "on a deterministic fitting-case query grid. They are diagnostic, not a "
            "causal attribution or a substitute for held-out performance gates."
        ),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }


def run(source: Path = SOURCE_RUN, output: Path = DEFAULT_OUTPUT):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new HRO HTF gradient-conflict audit directory")
    inputs = _validate_inputs(source)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_analysis",
        "source_experiment": EXPERIMENT_NAME,
        "source_protocol_sha256": inputs["source_protocol_sha256"],
        "source_path": str(inputs["source"].relative_to(ROOT)).replace("\\", "/"),
        "fit_case_ids": inputs["fit_case_ids"],
        "validation_case_ids_used": [],
        "sealed_test_case_ids_used": [],
        "candidates": list(base.CANDIDATES),
        "seeds": list(SEEDS),
        "data_sha256": inputs["data_sha256"],
        "checkpoint_sha256": inputs["checkpoint_sha256"],
        "checkpoint_protocol_sha256": inputs["checkpoint_protocol_sha256"],
        "query_protocol": {
            "time_indices": TIME_INDICES.tolist(),
            "time_grid": "8 evenly spaced native snapshots including entry and endpoint",
            "position_indices": POSITION_INDICES.tolist(),
            "position_grid": "51 evenly spaced native radial locations",
            "spatial_jitter": False,
            "late_htf_start": LATE_START,
        },
        "gradient_objectives": [
            "all-case normalized state loss",
            "all-case base field objective including entry and spatial-gradient terms",
            "per-material base field objectives",
            "all-case normalized entry field MSE",
            "recAS HTF normalized MSE over query times >= 0.5",
        ],
        "method": "checkpoint-only autograd; no optimizer, validation, sealed-test, or solver calls",
        "source_script_sha256": sha(Path(__file__)),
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
        "status": "completed_hro_late_htf_gradient_conflict_audit",
        "protocol_sha256": sha(output / "protocol.json"),
        "results_sha256": sha(output / "results.json"),
        "source_protocol_sha256": inputs["source_protocol_sha256"],
        "checkpoint_count": len(base.CANDIDATES) * len(SEEDS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }
    write(output / "audit.json", audit)
    verification = verify(output)
    return {
        "status": verification["status"],
        "checkpoint_count": verification["checkpoint_count"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "candidate_promoted": False,
        "aggregate": analysis["aggregate"],
    }


def verify(output: Path = DEFAULT_OUTPUT):
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if protocol["source_script_sha256"] != sha(Path(__file__)):
        raise ValueError("HTF gradient audit implementation changed")
    if sha(output / "protocol.json") != audit["protocol_sha256"]:
        raise ValueError("HTF gradient audit protocol hash mismatch")
    if sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("HTF gradient audit result hash mismatch")
    inputs = _validate_inputs(ROOT / protocol["source_path"])
    if inputs["source_protocol_sha256"] != protocol["source_protocol_sha256"]:
        raise ValueError("Source experiment protocol changed")
    if inputs["checkpoint_sha256"] != protocol["checkpoint_sha256"]:
        raise ValueError("Source checkpoint changed")
    if inputs["checkpoint_protocol_sha256"] != protocol["checkpoint_protocol_sha256"]:
        raise ValueError("Source checkpoint protocol changed")
    if inputs["data_sha256"] != protocol["data_sha256"]:
        raise ValueError("Source training data changed")
    if protocol["validation_case_ids_used"] or protocol["sealed_test_case_ids_used"]:
        raise ValueError("Unexpected non-fit case use")
    if saved["fresh_training_calls"] != 0 or saved["fresh_solver_calls"] != 0:
        raise ValueError("Audit unexpectedly trained a model or called a solver")
    replay = _compute_analysis(inputs)
    if replay != saved:
        raise ValueError("HTF gradient results did not reproduce exactly")
    return {
        "status": "verified_hro_late_htf_gradient_conflict_audit",
        "checkpoint_count": audit["checkpoint_count"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Measure objective-gradient alignment in existing HRO checkpoints.

This is a fixed-grid, training-case-only diagnostic. It performs no optimizer
updates and does not evaluate validation or sealed-test scores.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .hro_internal_validation import (
    FIT_CASE_IDS,
    SEALED_TEST_CASE_IDS,
    VALIDATION_CASE_IDS,
    _case_subset,
)
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, joint_loss


EXPERIMENT_NAME = "hro_temporal_material_time_gate_screen_20261127_r1"
SOURCE_RUN = ROOT / "evidence/experiments" / EXPERIMENT_NAME
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_late_sma_gradient_conflict_20261127_r1"
CANDIDATES = (
    "protected_state_control",
    "protected_state_recas_time_gate_light",
    "protected_state_recas_time_gate_moderate",
)
SEEDS = (20261121, 20261122, 20261123)
TIME_INDICES = np.linspace(0, 49, 8, dtype=int)
POSITION_INDICES = np.linspace(0, 100, 51, dtype=int)
LATE_START = 0.5


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _parameter_segments(named_parameters):
    offsets = {}
    cursor = 0
    labels = []
    for name, parameter in named_parameters:
        module = name.split(".", 1)[0]
        labels.append(module)
        offsets.setdefault(module, [cursor, cursor])
        cursor += parameter.numel()
        offsets[module][1] = cursor
    unique = list(dict.fromkeys(labels))
    if labels != [module for module in unique for _ in range(labels.count(module))]:
        raise ValueError("Top-level parameter modules are not contiguous")
    return {module: tuple(bounds) for module, bounds in offsets.items()}


def _gradient_vector(loss, parameters, retain_graph):
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=retain_graph,
        allow_unused=True,
    )
    return torch.cat([
        (torch.zeros_like(parameter) if gradient is None else gradient)
        .detach()
        .reshape(-1)
        for parameter, gradient in zip(parameters, gradients)
    ])


def _cosine(left: torch.Tensor, right: torch.Tensor) -> dict[str, float | None]:
    if left.shape != right.shape:
        raise ValueError("Gradient vectors must have identical shapes")
    left_norm = torch.linalg.vector_norm(left)
    right_norm = torch.linalg.vector_norm(right)
    denominator = left_norm * right_norm
    if float(denominator) == 0.0:
        cosine = None
        ratio = None if float(left_norm) == 0.0 else float(right_norm / left_norm)
    else:
        cosine = float(torch.dot(left, right) / denominator)
        ratio = float(right_norm / left_norm)
    return {
        "cosine": cosine,
        "left_l2": float(left_norm),
        "right_l2": float(right_norm),
        "right_to_left_norm_ratio": ratio,
    }


def _compare(left, right, module_segments):
    result = {"overall": _cosine(left, right), "by_module": {}}
    for module, (start, end) in module_segments.items():
        result["by_module"][module] = _cosine(left[start:end], right[start:end])
    return result


def _loss(prediction, state_truth, field_truth, model, times, positions, settings,
          late_time_weight=0.0, late_time_sample_weights=None):
    return joint_loss(
        prediction,
        state_truth,
        model.feature_scale,
        field_truth=field_truth,
        field_scale=model.decoder.field_scale,
        positions=positions,
        gradient_weight=float(settings["gradient_weight"]),
        curvature_weight=float(settings.get("curvature_weight", 0.0)),
        curvature_channel_weights=settings.get("curvature_channel_weights"),
        field_channel_weights=settings.get("field_channel_weights"),
        times=times,
        entry_time_weight=float(settings.get("entry_time_weight", 0.0)),
        late_time_weight=float(late_time_weight),
        late_time_start=float(settings.get("late_time_start", 0.0)),
        late_time_sample_weights=late_time_sample_weights,
        entry_field_weight=float(settings.get("entry_field_weight", 0.0)),
        state_block_weights=settings.get("state_block_weights"),
        state_stage_weights=settings.get("state_stage_weights"),
    )


def _subset(prediction, indices):
    return {key: value.index_select(0, indices) for key, value in prediction.items()
            if key in ("states", "fields")}


def _analyze_checkpoint(model_path, candidate, seed, settings, arrays, case_ids):
    model = HierarchicalStateOperator.load(model_path)
    model.eval()
    named_parameters = [(name, parameter) for name, parameter in model.named_parameters()
                        if parameter.requires_grad]
    if not named_parameters:
        raise ValueError("Checkpoint has no trainable parameters")
    parameter_names, parameters = zip(*named_parameters)
    module_segments = _parameter_segments(named_parameters)

    time_indices = torch.as_tensor(TIME_INDICES, dtype=torch.long)
    position_indices = torch.as_tensor(POSITION_INDICES, dtype=torch.long)
    times = time_indices.to(torch.float64) / 49.0
    positions = position_indices.to(torch.float64) / 100.0
    field_truth = arrays["fields"].index_select(3, time_indices).index_select(4, position_indices)
    material_features = torch.tensor([
        [0.0, 1.0] if _material(case_id) == "recAS" else [1.0, 0.0]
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

    base = _loss(prediction, arrays["states"], field_truth, model, times, positions, settings)
    state_indices = torch.arange(len(case_ids), dtype=torch.long)
    reca_indices = torch.tensor([i for i, case_id in enumerate(case_ids)
                                 if _material(case_id) == "recA"], dtype=torch.long)
    recas_indices = torch.tensor([i for i, case_id in enumerate(case_ids)
                                  if _material(case_id) == "recAS"], dtype=torch.long)
    if len(reca_indices) != 3 or len(recas_indices) != 3:
        raise ValueError("Expected three fitting cases per material")

    reca_prediction = _subset(prediction, reca_indices)
    reca_truth = arrays["states"].index_select(0, reca_indices)
    reca_fields = field_truth.index_select(0, reca_indices)
    reca_base = _loss(reca_prediction, reca_truth, reca_fields, model, times, positions, settings)
    recas_prediction = _subset(prediction, recas_indices)
    recas_truth = arrays["states"].index_select(0, recas_indices)
    recas_fields = field_truth.index_select(0, recas_indices)
    recas_base = _loss(recas_prediction, recas_truth, recas_fields, model, times, positions, settings)

    late_time_indices = torch.nonzero(times >= LATE_START, as_tuple=True)[0]
    recas_prediction_fields = prediction["fields"].index_select(0, recas_indices)[:, :, 0]
    recas_truth_fields = field_truth.index_select(0, recas_indices)[:, :, 0]
    late_sma_error = (
        recas_prediction_fields.index_select(2, late_time_indices) -
        recas_truth_fields.index_select(2, late_time_indices)
    ) / model.decoder.field_scale[0]
    late_sma = late_sma_error.square().mean()

    objectives = {
        "state_all": base["state"],
        "field_all": base["total"] - base["state"],
        "base_joint_all": base["total"],
        "field_recA": reca_base["total"] - reca_base["state"],
        "field_recAS": recas_base["total"] - recas_base["state"],
        "recAS_late_sma": late_sma,
    }

    gate_weight = float(settings.get("late_time_weight", 0.0))
    if gate_weight > 0.0:
        late_sample_weights = torch.tensor([
            float(settings["late_time_sample_weights"][_material(case_id)])
            for case_id in case_ids
        ], dtype=torch.float64)
        gated = _loss(
            prediction, arrays["states"], field_truth, model, times, positions, settings,
            late_time_weight=gate_weight,
            late_time_sample_weights=late_sample_weights,
        )
        objectives["candidate_gate_increment"] = gated["total"] - base["total"]

    gradients = {}
    items = list(objectives.items())
    for index, (name, objective) in enumerate(items):
        gradients[name] = _gradient_vector(
            objective, parameters, retain_graph=index < len(items) - 1
        )

    relation_pairs = {
        "state_vs_recAS_late_sma": ("state_all", "recAS_late_sma"),
        "field_all_vs_recAS_late_sma": ("field_all", "recAS_late_sma"),
        "base_joint_vs_recAS_late_sma": ("base_joint_all", "recAS_late_sma"),
        "recA_field_vs_recAS_late_sma": ("field_recA", "recAS_late_sma"),
        "recAS_field_vs_recAS_late_sma": ("field_recAS", "recAS_late_sma"),
    }
    if "candidate_gate_increment" in gradients:
        relation_pairs["base_joint_vs_candidate_gate_increment"] = (
            "base_joint_all", "candidate_gate_increment"
        )
    relations = {
        name: _compare(gradients[left], gradients[right], module_segments)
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
            "late_sma_start": LATE_START,
            "spatial_jitter": False,
        },
        "losses": {name: float(value.detach()) for name, value in objectives.items()},
        "gradient_l2": {name: float(torch.linalg.vector_norm(value))
                        for name, value in gradients.items()},
        "relations": relations,
    }


def _aggregate(rows):
    result = {}
    for candidate in CANDIDATES:
        candidate_rows = [row for row in rows if row["candidate"] == candidate]
        if len(candidate_rows) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} rows for {candidate}")
        relation_names = candidate_rows[0]["relations"]
        result[candidate] = {"seeds": list(SEEDS), "relations": {}}
        for relation in relation_names:
            by_seed = [row["relations"][relation] for row in candidate_rows]
            values = [entry["overall"]["cosine"] for entry in by_seed]
            valid = [value for value in values if value is not None]
            module_names = list(by_seed[0]["by_module"])
            modules = {}
            for module in module_names:
                module_values = [entry["by_module"][module]["cosine"] for entry in by_seed]
                module_valid = [value for value in module_values if value is not None]
                modules[module] = {
                    "values": module_values,
                    "mean": float(np.mean(module_valid)) if module_valid else None,
                    "negative_seed_count": sum(value < 0.0 for value in module_valid),
                }
            result[candidate]["relations"][relation] = {
                "values": values,
                "mean": float(np.mean(valid)) if valid else None,
                "sd": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                "negative_seed_count": sum(value < 0.0 for value in valid),
                "by_module": modules,
            }
    return result


def _validate_inputs(source: Path):
    source = Path(source).resolve()
    source_protocol_path = source / "protocol.json"
    if not source_protocol_path.is_file():
        raise FileNotFoundError(source_protocol_path)
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    if source_protocol.get("experiment") != EXPERIMENT_NAME:
        raise ValueError("Unexpected source experiment")
    if tuple(source_protocol.get("fit_case_ids", ())) != FIT_CASE_IDS:
        raise ValueError("Source fit split changed")
    if tuple(source_protocol.get("validation_case_ids", ())) != VALIDATION_CASE_IDS:
        raise ValueError("Source internal split changed")
    if set(FIT_CASE_IDS) & (set(VALIDATION_CASE_IDS) | set(SEALED_TEST_CASE_IDS)):
        raise ValueError("Fit and non-fit case identifiers overlap")
    if tuple(source_protocol.get("seeds", ())) != SEEDS:
        raise ValueError("Source seed list changed")
    if tuple(source_protocol.get("candidates", {}).keys()) != CANDIDATES:
        raise ValueError("Source candidate list changed")
    if source_protocol.get("sealed_test_cases_opened") is not False:
        raise ValueError("Source protocol does not attest to sealed-test isolation")
    if source_protocol.get("fresh_solver_calls") != 0:
        raise ValueError("Source protocol records physical solver calls")

    arrays, all_ids, data_hashes = training_data()
    if data_hashes != source_protocol.get("data_sha256"):
        raise ValueError("Training data snapshot checksum changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    checkpoint_hashes = {}
    checkpoint_protocol_hashes = {}
    for candidate in CANDIDATES:
        for seed in SEEDS:
            directory = source / candidate / f"s{seed}"
            checkpoint = directory / "model.pt"
            training_protocol_path = directory / "protocol.json"
            if not checkpoint.is_file() or not training_protocol_path.is_file():
                raise FileNotFoundError(f"Incomplete checkpoint bundle: {directory}")
            checkpoint_protocol = json.loads(training_protocol_path.read_text(encoding="utf-8"))
            if checkpoint_protocol.get("variant") != candidate or checkpoint_protocol.get("seed") != seed:
                raise ValueError(f"Checkpoint protocol mismatch: {directory}")
            if tuple(checkpoint_protocol.get("training_case_ids", ())) != FIT_CASE_IDS:
                raise ValueError(f"Checkpoint training split mismatch: {directory}")
            if checkpoint_protocol.get("data_sha256") != data_hashes:
                raise ValueError(f"Checkpoint data provenance mismatch: {directory}")
            checkpoint_hashes[f"{candidate}/s{seed}/model.pt"] = sha(checkpoint)
            checkpoint_protocol_hashes[f"{candidate}/s{seed}/protocol.json"] = sha(training_protocol_path)
    return {
        "source": source,
        "source_protocol": source_protocol,
        "source_protocol_sha256": sha(source_protocol_path),
        "data_sha256": data_hashes,
        "fit_arrays": fit_arrays,
        "fit_case_ids": list(FIT_CASE_IDS),
        "checkpoint_sha256": checkpoint_hashes,
        "checkpoint_protocol_sha256": checkpoint_protocol_hashes,
    }


def _compute_analysis(inputs):
    rows = []
    with threadpool_limits(limits=1):
        for candidate in CANDIDATES:
            settings = inputs["source_protocol"]["candidates"][candidate]
            for seed in SEEDS:
                model_path = inputs["source"] / candidate / f"s{seed}" / "model.pt"
                rows.append(_analyze_checkpoint(
                    model_path,
                    candidate,
                    seed,
                    settings,
                    inputs["fit_arrays"],
                    FIT_CASE_IDS,
                ))
    return {
        "status": "completed_hro_late_sma_gradient_conflict_analysis",
        "rows": rows,
        "aggregate": _aggregate(rows),
        "interpretation_limit": (
            "Cosines describe local parameter-gradient alignment at the saved checkpoints "
            "on a deterministic query grid. They are diagnostic, not a causal attribution "
            "or a substitute for held-out performance gates."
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
        raise FileExistsError("Use a new HRO gradient-conflict audit directory")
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
        "candidates": list(CANDIDATES),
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
            "late_sma_start": LATE_START,
        },
        "gradient_objectives": [
            "all-case normalized state loss",
            "all-case base field objective including entry and spatial-gradient terms",
            "per-material base field objective",
            "recAS SMA normalized MSE over query times >= 0.5",
            "actual candidate late-time gate increment over the base joint objective",
        ],
        "method": "checkpoint-only autograd; no optimizer, backward-compatible parameter updates, or solver calls",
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
        "status": "completed_hro_late_sma_gradient_conflict_audit",
        "protocol_sha256": sha(output / "protocol.json"),
        "results_sha256": sha(output / "results.json"),
        "source_protocol_sha256": inputs["source_protocol_sha256"],
        "checkpoint_count": len(CANDIDATES) * len(SEEDS),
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
        raise ValueError("Gradient audit implementation changed")
    if sha(output / "protocol.json") != audit["protocol_sha256"]:
        raise ValueError("Gradient audit protocol hash mismatch")
    if sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("Gradient audit result hash mismatch")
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
        raise ValueError("Gradient results did not reproduce exactly")
    return {
        "status": "verified_hro_late_sma_gradient_conflict_audit",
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

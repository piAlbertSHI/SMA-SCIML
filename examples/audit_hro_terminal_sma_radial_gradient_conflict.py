"""Audit radial-window terminal recAS-SMA gradient alignment.

This checkpoint-only diagnostic tests whether the localized third-cycle error
regions have a compatible gradient direction with the joint and entry-field
objectives. It uses fitting cases and saved composite checkpoints only.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import audit_hro_late_sma_gradient_conflict as base
from .hro_internal_validation import FIT_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_terminal_sma_radial_gradient_20261127_r2"
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1"
SOURCE_RUN = SOURCE_ROOT / "composite_projection_010"
SOURCE_PROTOCOL = SOURCE_ROOT / "protocol.json"
SEEDS = (20261121, 20261122, 20261123)
TIME_INDICES = np.asarray([0, 25, 37, 44, 49], dtype=int)
POSITION_INDICES = np.linspace(0, 100, 51, dtype=int)
TERMINAL_START = 0.9
RADIAL_WINDOWS = {
    "mid_radius": (0.25, 0.80),
    "inner_radius": (0.20, 0.50),
    "outer_mid_radius": (0.60, 0.85),
}


def _late_window_loss(prediction, truth, model, times, positions, case_ids, window):
    use = torch.tensor(
        [base._material(case_id) == "recAS" for case_id in case_ids],
        dtype=torch.bool,
        device=prediction["fields"].device,
    )
    lower, upper = window
    late = times >= TERMINAL_START
    radial = (positions >= lower) & (positions <= upper)
    selected = prediction["fields"][use][:, :, 0][:, :, late, :][:, :, :, radial]
    target = truth[use][:, :, 0][:, :, late, :][:, :, :, radial]
    error = (selected - target) / model.decoder.field_scale[0]
    return error.square().mean()


def _analyze(model_path: Path, seed: int, arrays: dict, settings: dict) -> dict:
    model = HierarchicalStateOperator.load(model_path)
    model.eval()
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    _, parameters = zip(*named)
    segments = base._parameter_segments(named)
    time_indices = torch.as_tensor(TIME_INDICES, dtype=torch.long)
    position_indices = torch.as_tensor(POSITION_INDICES, dtype=torch.long)
    times = time_indices.to(torch.float64) / 49.0
    positions = position_indices.to(torch.float64) / 100.0
    truth = arrays["fields"].index_select(3, time_indices).index_select(4, position_indices)
    material_features = torch.tensor([
        [0.0, 1.0] if base._material(case_id) == "recAS" else [1.0, 0.0]
        for case_id in FIT_CASE_IDS
    ], dtype=torch.float64)
    needs_material = bool(model.config.material_context or model.config.material_stage4_residual_head)
    prediction = model(
        arrays["initial"], arrays["control"], 2,
        times=times, positions=positions,
        material_features=material_features if needs_material else None,
    )
    base_loss = base._loss(prediction, arrays["states"], truth, model, times, positions, settings)
    entry_scaled = (
        prediction["fields"][:, :, :, 0] - truth[:, :, :, 0]
    ) / model.decoder.field_scale[None, None, :, None]
    recas = torch.tensor([
        base._material(case_id) == "recAS" for case_id in FIT_CASE_IDS
    ], dtype=torch.bool)
    recas_indices = torch.nonzero(recas, as_tuple=True)[0]
    recas_field = base._loss(
        base._subset(prediction, recas_indices),
        arrays["states"].index_select(0, recas_indices),
        truth.index_select(0, recas_indices), model, times, positions, settings,
    )["total"]
    objectives = {
        "base_joint": base_loss["total"],
        "entry_field": entry_scaled.square().mean(),
        "recAS_field": recas_field,
    }
    for name, window in RADIAL_WINDOWS.items():
        objectives[f"recAS_terminal_sma_{name}"] = _late_window_loss(
            prediction, truth, model, times, positions, FIT_CASE_IDS, window,
        )
    gradients = {}
    items = list(objectives.items())
    for index, (name, objective) in enumerate(items):
        gradients[name] = base._gradient_vector(
            objective, parameters, retain_graph=index < len(items) - 1,
        )
    relations = {}
    for window_name in RADIAL_WINDOWS:
        objective_name = f"recAS_terminal_sma_{window_name}"
        for protected_name in ("base_joint", "entry_field", "recAS_field"):
            relations[f"{protected_name}_vs_{window_name}"] = base._compare(
                gradients[protected_name], gradients[objective_name], segments,
            )
    return {
        "seed": seed,
        "checkpoint_sha256": sha(model_path),
        "query": {
            "time_indices": TIME_INDICES.tolist(),
            "times": times.tolist(),
            "position_indices": POSITION_INDICES.tolist(),
            "positions": positions.tolist(),
            "terminal_start": TERMINAL_START,
            "radial_windows": {name: list(window) for name, window in RADIAL_WINDOWS.items()},
        },
        "losses": {name: float(value.detach()) for name, value in objectives.items()},
        "relations": relations,
    }


def _aggregate(rows: list[dict]) -> dict:
    result = {}
    for relation in rows[0]["relations"]:
        entries = [row["relations"][relation] for row in rows]
        values = [entry["overall"]["cosine"] for entry in entries]
        result[relation] = {
            "values": values,
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
            "negative_seed_count": sum(value < 0.0 for value in values),
        }
    return result


def _compute(source: Path, arrays: dict, settings: dict) -> dict:
    rows = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            rows.append(_analyze(source / f"s{seed}/model.pt", seed, arrays, settings))
    return {
        "status": "completed_hro_terminal_sma_radial_gradient_conflict_audit",
        "rows": rows,
        "aggregate": _aggregate(rows),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new radial-gradient audit directory")
    arrays, all_ids, hashes = training_data()
    arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    source_protocol = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    settings = source_protocol["source_control_settings"]
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_analysis",
        "experiment": "hro_terminal_sma_radial_gradient_conflict_20261127_r2",
        "source_run": SOURCE_RUN.relative_to(ROOT).as_posix(),
        "source_protocol": SOURCE_PROTOCOL.relative_to(ROOT).as_posix(),
        "source_protocol_sha256": sha(SOURCE_PROTOCOL),
        "seeds": list(SEEDS),
        "fit_case_ids": list(FIT_CASE_IDS),
        "data_sha256": hashes,
        "query_protocol": {
            "time_indices": TIME_INDICES.tolist(),
            "position_indices": POSITION_INDICES.tolist(),
            "terminal_start": TERMINAL_START,
            "radial_windows": {name: list(window) for name, window in RADIAL_WINDOWS.items()},
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    write(output / "protocol.json", protocol)
    write(output / "results.json", _compute(SOURCE_RUN, arrays, settings))
    audit = {
        "status": "completed_hro_terminal_sma_radial_gradient_conflict_audit",
        "protocol_sha256": sha(output / "protocol.json"),
        "results_sha256": sha(output / "results.json"),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }
    write(output / "audit.json", audit)
    return verify(output)


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    results = json.loads((output / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if sha(output / "protocol.json") != audit["protocol_sha256"]:
        raise ValueError("Radial-gradient protocol hash mismatch")
    if sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("Radial-gradient result hash mismatch")
    if protocol["data_sha256"] != training_data()[2]:
        raise ValueError("Training snapshot checksum changed")
    arrays, all_ids, _ = training_data()
    arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    source = ROOT / protocol["source_run"]
    source_protocol_path = ROOT / protocol["source_protocol"]
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    if sha(source_protocol_path) != protocol["source_protocol_sha256"]:
        raise ValueError("Source protocol changed")
    replay = _compute(source, arrays, source_protocol["source_control_settings"])
    if replay != results:
        raise ValueError("Radial-gradient audit did not reproduce exactly")
    return {
        "status": "verified_hro_terminal_sma_radial_gradient_conflict_audit",
        "checkpoint_count": len(SEEDS),
        "window_count": len(RADIAL_WINDOWS),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

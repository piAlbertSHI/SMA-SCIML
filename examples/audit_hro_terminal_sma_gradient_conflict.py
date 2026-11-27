"""Audit terminal recAS-SMA gradient alignment at the selected HTF candidate.

This checkpoint-only diagnostic uses fitting cases and a fixed query grid. It
does not update parameters, call a solver, or evaluate validation/test scores.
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


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_terminal_sma_gradient_conflict_20261127_r1"
SOURCE_RUN = ROOT / "evidence/local_studies/hro_htf_multiconstraint_screen_20261127_r1/htf_multi_constraint_projection_010"
SEEDS = (20261121, 20261122, 20261123)
TIME_INDICES = np.asarray([0, 25, 37, 44, 49], dtype=int)
POSITION_INDICES = np.linspace(0, 100, 51, dtype=int)
TERMINAL_START = 0.9


def _late_loss(prediction, truth, model, times, case_ids, channel: int):
    use = torch.tensor(
        [base._material(case_id) == "recAS" for case_id in case_ids],
        dtype=torch.bool,
        device=prediction["fields"].device,
    )
    late = times >= TERMINAL_START
    selected = prediction["fields"][use][:, :, channel][:, :, late, :]
    target = truth[use][:, :, channel][:, :, late, :]
    error = (selected - target) / model.decoder.field_scale[channel]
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
        times=times,
        positions=positions,
        material_features=material_features if needs_material else None,
    )
    base_loss = base._loss(prediction, arrays["states"], truth, model, times, positions, settings)
    entry_scaled = (
        prediction["fields"][:, :, :, 0] - truth[:, :, :, 0]
    ) / model.decoder.field_scale[None, None, :, None]
    recas = torch.tensor([
        base._material(case_id) == "recAS" for case_id in FIT_CASE_IDS
    ], dtype=torch.bool)
    terminal_sma = _late_loss(prediction, truth, model, times, FIT_CASE_IDS, 0)
    terminal_htf = _late_loss(prediction, truth, model, times, FIT_CASE_IDS, 1)
    recas_field = base._loss(
        base._subset(prediction, torch.nonzero(recas, as_tuple=True)[0]),
        arrays["states"].index_select(0, torch.nonzero(recas, as_tuple=True)[0]),
        truth.index_select(0, torch.nonzero(recas, as_tuple=True)[0]),
        model, times, positions, settings,
    )["total"]
    objectives = {
        "base_joint": base_loss["total"],
        "entry_field": entry_scaled.square().mean(),
        "recAS_field": recas_field,
        "recAS_terminal_sma": terminal_sma,
        "recAS_terminal_htf": terminal_htf,
    }
    gradients = {}
    items = list(objectives.items())
    for index, (name, objective) in enumerate(items):
        gradients[name] = base._gradient_vector(
            objective, parameters, retain_graph=index < len(items) - 1,
        )
    pairs = {
        "base_vs_terminal_sma": ("base_joint", "recAS_terminal_sma"),
        "entry_vs_terminal_sma": ("entry_field", "recAS_terminal_sma"),
        "recAS_field_vs_terminal_sma": ("recAS_field", "recAS_terminal_sma"),
        "terminal_htf_vs_terminal_sma": ("recAS_terminal_htf", "recAS_terminal_sma"),
    }
    return {
        "seed": seed,
        "checkpoint_sha256": sha(model_path),
        "query": {
            "time_indices": TIME_INDICES.tolist(),
            "times": times.tolist(),
            "position_indices": POSITION_INDICES.tolist(),
            "positions": positions.tolist(),
            "terminal_start": TERMINAL_START,
        },
        "losses": {name: float(value.detach()) for name, value in objectives.items()},
        "relations": {
            name: base._compare(gradients[left], gradients[right], segments)
            for name, (left, right) in pairs.items()
        },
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
        "status": "completed_hro_terminal_sma_gradient_conflict_audit",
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
        raise FileExistsError("Use a new terminal-SMA gradient audit directory")
    arrays, all_ids, hashes = training_data()
    arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    source_protocol = json.loads((base.SOURCE_RUN / "protocol.json").read_text(encoding="utf-8"))
    settings = source_protocol["candidates"]["protected_state_control"]
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_analysis",
        "experiment": "hro_terminal_sma_gradient_conflict_20261127_r1",
        "source_run": SOURCE_RUN.relative_to(ROOT).as_posix(),
        "control_source_run": base.SOURCE_RUN.relative_to(ROOT).as_posix(),
        "source_protocol_sha256": sha(base.SOURCE_RUN / "protocol.json"),
        "seeds": list(SEEDS),
        "fit_case_ids": list(FIT_CASE_IDS),
        "data_sha256": hashes,
        "query_protocol": {
            "time_indices": TIME_INDICES.tolist(),
            "position_indices": POSITION_INDICES.tolist(),
            "terminal_start": TERMINAL_START,
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "validation_scores_evaluated": False,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    write(output / "protocol.json", protocol)
    results = _compute(SOURCE_RUN, arrays, settings)
    write(output / "results.json", results)
    audit = {
        "status": "completed_hro_terminal_sma_gradient_conflict_audit",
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
        raise ValueError("Terminal-SMA protocol hash mismatch")
    if sha(output / "results.json") != audit["results_sha256"]:
        raise ValueError("Terminal-SMA result hash mismatch")
    if protocol["data_sha256"] != training_data()[2]:
        raise ValueError("Training snapshot checksum changed")
    arrays, all_ids, _ = training_data()
    arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    source = ROOT / protocol["source_run"]
    control_source = ROOT / protocol["control_source_run"]
    if sha(control_source / "protocol.json") != protocol["source_protocol_sha256"]:
        raise ValueError("Control source protocol changed")
    source_protocol = json.loads((control_source / "protocol.json").read_text(encoding="utf-8"))
    replay = _compute(source, arrays, source_protocol["candidates"]["protected_state_control"])
    if replay != results:
        raise ValueError("Terminal-SMA gradient audit did not reproduce exactly")
    return {
        "status": "verified_hro_terminal_sma_gradient_conflict_audit",
        "checkpoint_count": len(SEEDS),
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

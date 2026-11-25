"""Screen an explicit material-conditioned HRO branch on the fixed split."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .hro_internal_validation import BLOCKS, FIT_CASE_IDS, VALIDATION_CASE_IDS, _aggregate, _case_subset, _rmse
from .hro_spatial_ablation import _train_one
from .hro_temporal_profile_ablation import BASE, _temporal_score
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


SEEDS = (20261121, 20261122, 20261123)
UPDATES = 120
BATCH_CASES = 2
LR = 0.0003
RAW_OUTPUT = ROOT / "evidence/experiments/hro_temporal_material_context_20261126_r1"
REFERENCE_ROOT = ROOT / "evidence/experiments/hro_temporal_profile_screening_20261126_r1/protected_state_control"
COMPACT_OUTPUT = ROOT / "evidence/local_studies/hro_material_context_screen_20261126"
SETTINGS = {**BASE, "material_context": True}


def _aggregate_temporal(rows: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    result = _aggregate({name: [row["base"] for row in values] for name, values in rows.items()}, SEEDS)
    for name, values in rows.items():
        result[name]["temporal"] = {}
        for key in values[0]["temporal"]:
            metric_values = [row["temporal"][key] for row in values]
            result[name]["temporal"][key] = {
                "mean": float(np.mean(metric_values)),
                "sd": float(np.std(metric_values, ddof=1)),
                "values": metric_values,
                "seeds": list(SEEDS),
            }
    return result


def _material_features(case_ids: list[str]) -> torch.Tensor:
    return torch.tensor([
        [0., 1.] if '_recas_' in case_id.lower() else [1., 0.]
        for case_id in case_ids
    ], dtype=torch.float64)


def _predict_context(model: HierarchicalStateOperator, arrays: dict[str, torch.Tensor], case_ids: list[str]) -> dict[str, np.ndarray]:
    times = torch.linspace(0., 1., 50, dtype=torch.float64)
    positions = torch.linspace(0., 1., 101, dtype=torch.float64)
    with torch.no_grad():
        output = model(arrays['initial'], arrays['control'], 2, times=times, positions=positions,
                       material_features=_material_features(case_ids))
    return {key: output[key].cpu().numpy() for key in ('states', 'fields')}


def _score_context(model: HierarchicalStateOperator, arrays: dict[str, torch.Tensor], case_ids: list[str]) -> dict[str, object]:
    prediction = _predict_context(model, arrays, case_ids)
    truth_states = arrays['states'].numpy()
    truth_fields = arrays['fields'].numpy()
    state = {name: _rmse(prediction['states'][:, :, sl], truth_states[:, :, sl]) for name, sl in BLOCKS.items()}
    field = {
        'sma_entry_K': _rmse(prediction['fields'][:, :, 0, 0, :], truth_fields[:, :, 0, 0, :]),
        'htf_entry_K': _rmse(prediction['fields'][:, :, 1, 0, :], truth_fields[:, :, 1, 0, :]),
        'sma_future_K': _rmse(prediction['fields'][:, :, 0, 1:, :], truth_fields[:, :, 0, 1:, :]),
        'htf_future_K': _rmse(prediction['fields'][:, :, 1, 1:, :], truth_fields[:, :, 1, 1:, :]),
    }
    field['combined_future_K'] = float(np.mean([field['sma_future_K'], field['htf_future_K']]))
    per_material = {}
    for material in ('recA', 'recAS'):
        use = np.asarray([(('_recas_' in case_id.lower()) == (material == 'recAS')) for case_id in case_ids])
        per_material[material] = {
            'case_count': int(use.sum()),
            'state_sma_K': _rmse(prediction['states'][use, :, BLOCKS['sma_K']], truth_states[use, :, BLOCKS['sma_K']]),
            'state_htf2_K': _rmse(prediction['states'][use, :, BLOCKS['htf2_K']], truth_states[use, :, BLOCKS['htf2_K']]),
            'sma_future_K': _rmse(prediction['fields'][use, :, 0, 1:, :], truth_fields[use, :, 0, 1:, :]),
            'htf_future_K': _rmse(prediction['fields'][use, :, 1, 1:, :], truth_fields[use, :, 1, 1:, :]),
        }
        per_material[material]['combined_future_K'] = float(np.mean([per_material[material]['sma_future_K'], per_material[material]['htf_future_K']]))
    return {'case_ids': list(case_ids), 'state': state, 'field': field, 'per_material': per_material}


def _temporal_score_context(model: HierarchicalStateOperator, arrays: dict[str, torch.Tensor], case_ids: list[str]) -> dict[str, float]:
    prediction = _predict_context(model, arrays, case_ids)
    truth = arrays['fields'].numpy()
    times = np.linspace(0., 1., truth.shape[3])
    late = times >= .7
    midlate = times >= .4
    return {
        'sma_late_K': _rmse(prediction['fields'][:, :, 0, late, :], truth[:, :, 0, late, :]),
        'sma_midlate_K': _rmse(prediction['fields'][:, :, 0, midlate, :], truth[:, :, 0, midlate, :]),
        'htf_late_K': _rmse(prediction['fields'][:, :, 1, late, :], truth[:, :, 1, late, :]),
    }


def _gate(candidate: dict[str, object], reference: dict[str, object]) -> dict[str, object]:
    state_ratios = {
        key: candidate["state"][key]["mean"] / reference["state"][key]["mean"] - 1.0
        for key in candidate["state"]
    }
    material_safe = all(
        candidate["per_material"][material]["combined_future_K"]["mean"] <= reference["per_material"][material]["combined_future_K"]["mean"]
        for material in ("recA", "recAS")
    )
    entry_safe = all(candidate["field"][key]["mean"] <= reference["field"][key]["mean"] for key in ("sma_entry_K", "htf_entry_K"))
    late_safe = candidate["temporal"]["sma_late_K"]["mean"] <= reference["temporal"]["sma_late_K"]["mean"]
    seed_safe = all(a <= b for a, b in zip(candidate["temporal"]["sma_late_K"]["values"], reference["temporal"]["sma_late_K"]["values"]))
    return {
        "state_safe": bool(max(state_ratios.values()) <= 0.05),
        "entry_safe": bool(entry_safe),
        "material_field_safe": bool(material_safe),
        "late_sma_improved_or_preserved": bool(late_safe),
        "three_seed_late_sma_non_regression": bool(seed_safe),
        "max_state_regression_fraction": float(max(state_ratios.values())),
        "late_sma_change_fraction": float(candidate["temporal"]["sma_late_K"]["mean"] / reference["temporal"]["sma_late_K"]["mean"] - 1.0),
        "passed": bool(max(state_ratios.values()) <= 0.05 and entry_safe and material_safe and late_safe and seed_safe),
    }


def _load_validation(model: HierarchicalStateOperator, arrays: dict[str, torch.Tensor]) -> dict[str, object]:
    case_ids = list(VALIDATION_CASE_IDS)
    return {"base": _score_context(model, arrays, case_ids), "temporal": _temporal_score_context(model, arrays, case_ids)}


def run(raw_output: Path = RAW_OUTPUT, compact_output: Path = COMPACT_OUTPUT, updates: int = UPDATES, batch_cases: int = BATCH_CASES, lr: float = LR, settings_override: dict[str, object] | None = None) -> dict[str, object]:
    raw_output = Path(raw_output).resolve()
    compact_output = Path(compact_output).resolve()
    if raw_output.exists() or compact_output.exists():
        raise FileExistsError("use new material-context screen directories")
    arrays, all_ids, data_hashes = training_data()
    if set(all_ids) != set(FIT_CASE_IDS + VALIDATION_CASE_IDS):
        raise ValueError("unexpected HRO fit and validation split")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    settings = {**SETTINGS, **(settings_override or {})}
    protocol = {
        "status": "written_before_material_context_screen",
        "experiment": "hro_temporal_material_context_20261126_r1",
        "architecture": {"material_context": True, "material_context_dim": 2, "conditioning": "one-hot recA/recAS FiLM projection"},
        "seeds": list(SEEDS),
        "updates_per_seed": updates,
        "batch_cases": batch_cases,
        "learning_rate": lr,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "settings": settings,
        "data_sha256": data_hashes,
        "reference_root": str(REFERENCE_ROOT.relative_to(ROOT)).replace("\\", "/"),
        "reference_protocol_sha256": sha(REFERENCE_ROOT.parent / "protocol.json"),
        "source_sha256": {
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
            "examples/hro_spatial_ablation.py": sha(ROOT / "examples/hro_spatial_ablation.py"),
            "examples/audit_hro_material_context_screen.py": sha(ROOT / "examples/audit_hro_material_context_screen.py"),
        },
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    raw_output.mkdir(parents=True)
    write(raw_output / "protocol.json", protocol)
    rows = {"material_context": [], "protected_state_control": []}
    fit_seconds = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            destination = raw_output / "material_context" / f"s{seed}"
            fit = _train_one(destination, fit_arrays, list(FIT_CASE_IDS), data_hashes, "material_context", seed,
                             updates, batch_cases, lr, settings_override=settings)
            fit_seconds[f"material_context/s{seed}"] = fit["training_seconds"]
            model = HierarchicalStateOperator.load(destination / "model.pt")
            validation = _load_validation(model, validation_arrays)
            write(destination / "validation.json", validation)
            rows["material_context"].append(validation)
            reference_validation = json.loads((REFERENCE_ROOT / f"s{seed}" / "validation.json").read_text(encoding="utf-8"))
            rows["protected_state_control"].append(reference_validation)
    aggregate = _aggregate_temporal(rows)
    gates = {"material_context": _gate(aggregate["material_context"], aggregate["protected_state_control"])}
    compact = {
        "status": "completed_hro_material_context_screen",
        "protocol_sha256": sha(raw_output / "protocol.json"),
        "data_sha256": data_hashes,
        "aggregate": aggregate,
        "gates": gates,
        "fit_seconds_by_run": fit_seconds,
        "total_fit_seconds": float(sum(fit_seconds.values())),
        "total_seconds": float(time.perf_counter() - started),
        "fresh_training_calls": len(SEEDS),
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "interpretation": "The explicit material-conditioned branch is an in-domain architecture screen on the fixed HRO split. It does not establish unseen-material transfer because both material indicators are represented during fitting.",
    }
    compact_output.mkdir(parents=True)
    write(compact_output / "audit.json", compact)
    return {
        "status": compact["status"],
        "passed": gates["material_context"]["passed"],
        "max_state_regression_fraction": gates["material_context"]["max_state_regression_fraction"],
        "late_sma_change_fraction": gates["material_context"]["late_sma_change_fraction"],
        "fresh_training_calls": compact["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def verify(compact_output: Path = COMPACT_OUTPUT) -> dict[str, object]:
    report = json.loads((Path(compact_output).resolve() / "audit.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_hro_material_context_screen":
        raise ValueError("unexpected material-context status")
    if report["fresh_training_calls"] != 3 or report["fresh_solver_calls"] != 0:
        raise ValueError("unexpected material-context computation count")
    return {"status": "verified_hro_material_context_screen", "passed": report["gates"]["material_context"]["passed"], "fresh_solver_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-output", type=Path, default=RAW_OUTPUT)
    parser.add_argument("--compact-output", type=Path, default=COMPACT_OUTPUT)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--batch-cases", type=int, default=BATCH_CASES)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--zero-init", action="store_true")
    parser.add_argument("--context-scale", type=float, default=1.0)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    settings_override = {"material_context_zero_init": True, "material_context_scale": args.context_scale} if args.zero_init else None
    result = verify(args.compact_output) if args.verify_only else run(args.raw_output, args.compact_output, args.updates, args.batch_cases, args.lr, settings_override)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

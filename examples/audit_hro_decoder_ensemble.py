"""Audit an HRO checkpoint ensemble on internal and sealed cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import cohorts, data, infer
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _case_subset, _score
from .hro_temporal_profile_ablation import _temporal_score
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hro_ensemble import HROEnsemble


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_fluid_head_ensemble_audit_20261124"
SOURCE_MAP = {
    "protected_state_control": ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124",
    "fluid_separated_balanced": ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124",
}


def _paths(source: Path, candidate: str, seeds: list[int]) -> list[Path]:
    return [source / candidate / f"s{seed}" / "model.pt" for seed in seeds]


def _member_dispersion(ensemble: HROEnsemble, arrays: dict[str, torch.Tensor]) -> dict[str, float]:
    times = torch.linspace(0, 1, 50, dtype=torch.float64)
    positions = torch.linspace(0, 1, 101, dtype=torch.float64)
    with torch.no_grad():
        output = ensemble(arrays["initial"], arrays["control"], 2,
                          times=times, positions=positions)
    return {
        "state_mean_std": float(output["states_std"].mean()),
        "future_field_mean_std": float(output["fields_std"][:, :, :, 1:, :].mean()),
        "sma_future_field_mean_std": float(output["fields_std"][:, :, 0, 1:, :].mean()),
        "htf_future_field_mean_std": float(output["fields_std"][:, :, 1, 1:, :].mean()),
    }


def _ensemble_gates(results: dict[str, dict[str, object]]) -> dict[str, object]:
    reference = results["protected_state_control"]["internal_validation"]["base"]
    gates = {}
    for candidate, result in results.items():
        metrics = result["internal_validation"]["base"]
        state_ratios = {
            key: metrics["state"][key] / reference["state"][key] - 1.0
            for key in metrics["state"]
        }
        entry_safe = all(
            metrics["field"][key] <= reference["field"][key]
            for key in ("sma_entry_K", "htf_entry_K")
        )
        material_safe = all(
            metrics["per_material"][material]["combined_future_K"]
            <= reference["per_material"][material]["combined_future_K"]
            for material in ("recA", "recAS")
        )
        late_sma_safe = (
            result["internal_validation"]["temporal"]["sma_late_K"]
            <= results["protected_state_control"]["internal_validation"]["temporal"]["sma_late_K"]
        )
        gates[candidate] = {
            "state_safe": bool(max(state_ratios.values()) <= 0.05),
            "entry_safe": bool(entry_safe),
            "material_field_safe": bool(material_safe),
            "late_sma_improved_or_preserved": bool(late_sma_safe),
            "max_state_regression_fraction": float(max(state_ratios.values())),
            "late_sma_change_fraction": float(
                result["internal_validation"]["temporal"]["sma_late_K"]
                / results["protected_state_control"]["internal_validation"]["temporal"]["sma_late_K"]
                - 1.0
            ),
            "passed": bool(
                candidate != "protected_state_control"
                and max(state_ratios.values()) <= 0.05
                and entry_safe
                and material_safe
                and late_sma_safe
            ),
        }
    return gates


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("Use a new HRO ensemble audit directory")
    arrays, all_ids, hashes = training_data()
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    d, provenance = data()
    seeds = [20261121, 20261122, 20261123]
    test_ids = sorted(d["case_ids"][d["split"] == "test"].tolist())
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_ensemble_audit",
        "candidates": list(SOURCE_MAP),
        "source_map": {name: str(path.relative_to(ROOT)).replace("\\", "/") for name, path in SOURCE_MAP.items()},
        "seeds": seeds,
        "internal_fit_case_ids": list(FIT_CASE_IDS),
        "internal_validation_case_ids": list(VALIDATION_CASE_IDS),
        "sealed_test_case_ids": test_ids,
        "selection_boundary": "fluid_separated_balanced was selected by the prior internal 6/2 gate before this ensemble audit",
        "data_sha256": hashes,
        "state_snapshot_sha256": provenance["snapshot_sha256"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    results = {}
    with threadpool_limits(limits=1):
        for candidate, source in SOURCE_MAP.items():
            paths = _paths(source, candidate, seeds)
            if not all(path.is_file() for path in paths):
                raise FileNotFoundError(f"Missing ensemble checkpoint for {candidate}")
            ensemble = HROEnsemble.load(paths)
            internal = {
                "base": _score(ensemble, validation_arrays, VALIDATION_CASE_IDS),
                "temporal": _temporal_score(ensemble, validation_arrays),
            }
            test = cohorts(infer(ensemble, d), d)
            result = {
                "candidate": candidate,
                "checkpoint_sha256": {str(seed): sha(path) for seed, path in zip(seeds, paths)},
                "member_count": len(paths),
                "internal_validation": internal,
                "sealed_test": test,
                "internal_member_dispersion": _member_dispersion(ensemble, validation_arrays),
            }
            write(output / f"{candidate}.json", result)
            results[candidate] = result
    gates = _ensemble_gates(results)
    summary = {
        "status": "completed_hro_decoder_ensemble_audit",
        "selected_candidate": "fluid_separated_balanced",
        "selection_boundary": protocol["selection_boundary"],
        "results": results,
        "gates": gates,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "candidate_count": len(results),
        "member_count": len(seeds),
        "sealed_test_cases": len(test_ids),
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if hashes != protocol["data_sha256"]:
        raise ValueError("Training snapshot changed")
    d, provenance = data()
    if provenance["snapshot_sha256"] != protocol["state_snapshot_sha256"]:
        raise ValueError("State snapshot changed")
    validation_arrays = _case_subset(arrays, all_ids, protocol["internal_validation_case_ids"])
    replay_results = {}
    with threadpool_limits(limits=1):
        for candidate, relative_source in protocol["source_map"].items():
            source = ROOT / relative_source
            paths = _paths(source, candidate, protocol["seeds"])
            ensemble = HROEnsemble.load(paths)
            replay_results[candidate] = {
                "candidate": candidate,
                "checkpoint_sha256": {
                    str(seed): sha(path) for seed, path in zip(protocol["seeds"], paths)
                },
                "member_count": len(paths),
                "internal_validation": {
                    "base": _score(ensemble, validation_arrays, protocol["internal_validation_case_ids"]),
                    "temporal": _temporal_score(ensemble, validation_arrays),
                },
                "sealed_test": cohorts(infer(ensemble, d), d),
                "internal_member_dispersion": _member_dispersion(ensemble, validation_arrays),
            }
    if replay_results != summary["results"]:
        raise ValueError("Ensemble replay mismatch")
    if _ensemble_gates(replay_results) != summary["gates"]:
        raise ValueError("Ensemble gate replay mismatch")
    return {
        "status": "verified_hro_decoder_ensemble_audit",
        "candidate_count": len(replay_results),
        "checkpoint_replays": sum(len(protocol["seeds"]) for _ in replay_results),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

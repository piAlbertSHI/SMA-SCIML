"""Read-only material-stratified audit for the selected HRO ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .formal_hierarchical import data, infer, score
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hro_ensemble import HROEnsemble


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124"
DEFAULT_SELECTION_AUDIT = ROOT / "evidence/local_studies/hro_fluid_head_ensemble_audit_20261124_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_fluid_head_ensemble_materials_20261125"
SEEDS = (20261121, 20261122, 20261123)
CANDIDATES = ("protected_state_control", "fluid_separated_balanced")


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _checkpoint_paths(source: Path, candidate: str) -> list[Path]:
    return [source / candidate / f"s{seed}" / "model.pt" for seed in SEEDS]


def run(
    source: Path = DEFAULT_SOURCE,
    output: Path = DEFAULT_OUTPUT,
    selection_audit: Path = DEFAULT_SELECTION_AUDIT,
) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new material-stratified ensemble audit directory")
    d, provenance = data()
    test = np.flatnonzero(d["split"] == "test")
    material_indices = {
        material: np.asarray([i for i in test if _material(str(d["case_ids"][i])) == material], dtype=int)
        for material in ("recA", "recAS")
    }
    fixed_material_indices = {
        material: np.asarray(
            [i for i in indices if int(d["cycles"][i]) == 3], dtype=int
        )
        for material, indices in material_indices.items()
    }
    source_summary = json.loads((selection_audit / "summary.json").read_text(encoding="utf-8"))
    if source_summary.get("selected_candidate") != "fluid_separated_balanced":
        raise ValueError("Selected ensemble boundary changed")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_material_stratified_inference",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source / "summary.json"),
        "selection_audit": str(selection_audit.relative_to(ROOT)).replace("\\", "/"),
        "selection_audit_sha256": sha(selection_audit / "summary.json"),
        "data_snapshot_sha256": provenance["snapshot_sha256"],
        "candidate_names": list(CANDIDATES),
        "seeds": list(SEEDS),
        "test_case_ids_by_material": {
            material: d["case_ids"][indices].tolist()
            for material, indices in material_indices.items()
        },
        "fixed_three_cycle_case_ids_by_material": {
            material: d["case_ids"][indices].tolist()
            for material, indices in fixed_material_indices.items()
        },
        "selection_boundary": "The ensemble candidate was selected before this material-stratified audit",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    results: dict[str, object] = {}
    with threadpool_limits(limits=1):
        for candidate in CANDIDATES:
            paths = _checkpoint_paths(source, candidate)
            ensemble = HROEnsemble.load(paths)
            prediction = infer(ensemble, d)
            results[candidate] = {
                "candidate": candidate,
                "member_count": len(paths),
                "checkpoint_sha256": {str(seed): sha(path) for seed, path in zip(SEEDS, paths)},
                "all_test_by_material": {
                    material: score(prediction, d, indices)
                    for material, indices in material_indices.items()
                },
                "fixed_three_cycle_by_material": {
                    material: score(prediction, d, indices)
                    for material, indices in fixed_material_indices.items()
                },
            }
    summary = {
        "status": "completed_hro_ensemble_material_stratified_audit",
        "selection_boundary": protocol["selection_boundary"],
        "selected_candidate": "fluid_separated_balanced",
        "results": results,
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
        "candidate_count": len(CANDIDATES),
        "material_count": len(material_indices),
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    d, provenance = data()
    if provenance["snapshot_sha256"] != protocol["data_snapshot_sha256"]:
        raise ValueError("State snapshot changed")
    test = np.flatnonzero(d["split"] == "test")
    material_indices = {
        material: np.asarray([i for i in test if _material(str(d["case_ids"][i])) == material], dtype=int)
        for material in ("recA", "recAS")
    }
    fixed_material_indices = {
        material: np.asarray([i for i in indices if int(d["cycles"][i]) == 3], dtype=int)
        for material, indices in material_indices.items()
    }
    source = ROOT / protocol["source"]
    selection_audit = ROOT / protocol["selection_audit"]
    selection_summary = json.loads((selection_audit / "summary.json").read_text(encoding="utf-8"))
    if selection_summary.get("selected_candidate") != "fluid_separated_balanced":
        raise ValueError("Selected ensemble boundary changed")
    replay: dict[str, object] = {}
    with threadpool_limits(limits=1):
        for candidate in protocol["candidate_names"]:
            paths = _checkpoint_paths(source, candidate)
            prediction = infer(HROEnsemble.load(paths), d)
            replay[candidate] = {
                "candidate": candidate,
                "member_count": len(paths),
                "checkpoint_sha256": {str(seed): sha(path) for seed, path in zip(SEEDS, paths)},
                "all_test_by_material": {
                    material: score(prediction, d, indices)
                    for material, indices in material_indices.items()
                },
                "fixed_three_cycle_by_material": {
                    material: score(prediction, d, indices)
                    for material, indices in fixed_material_indices.items()
                },
            }
    if replay != summary["results"]:
        raise ValueError("Material-stratified replay mismatch")
    return {
        "status": "verified_hro_ensemble_material_stratified_audit",
        "candidate_count": len(replay),
        "material_count": len(material_indices),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--selection-audit", type=Path, default=DEFAULT_SELECTION_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output, args.selection_audit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

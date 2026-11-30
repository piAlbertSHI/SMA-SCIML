"""Measure local HTF objective alignment in frozen stage-4 adapters.

This is a checkpoint-only diagnostic. It evaluates gradients on the fixed six
fitting cases for the shared and material-conditioned stage-4 adapter heads.
No optimizer update, validation/test selection, or physical-solver call is
performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import audit_hro_htf_mid_candidate_gradient_localization as localization
from .hro_internal_validation import FIT_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha


EXPERIMENT_NAME = "hro_htf_stage4_adapter_gradient_alignment_20261129_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies" / EXPERIMENT_NAME
SEEDS = (20261121, 20261122, 20261123)
SOURCE_ROOT = ROOT / "evidence/local_studies/hro_htf_stage4_material_adapter_20261129_r1"
SOURCE_PROTOCOL = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/protocol.json"
CANDIDATES = {
    "material_adapter_scale_010": "material_stage4_htf_adapter_scale_010",
    "material_adapter_scale_020": "material_stage4_htf_adapter_scale_020",
}


def _model_path(branch: str, seed: int) -> Path:
    path = SOURCE_ROOT / branch / f"s{seed}" / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _numeric_close(left, right, tolerance: float = 1e-11) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_numeric_close(left[k], right[k], tolerance) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_numeric_close(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(left, right, rtol=tolerance, atol=tolerance))
    return left == right


def _gradient_row(model_path: Path, fit_arrays: dict[str, torch.Tensor], settings: dict) -> dict:
    losses, gradient_l2, relations = localization._objective_gradients(
        model_path, fit_arrays, settings, list(FIT_CASE_IDS),
    )
    return {
        "model_sha256": sha(model_path),
        "losses": losses,
        "gradient_l2": gradient_l2,
        "relations": relations,
    }


def _aggregate(rows: dict[str, list[dict]]) -> dict:
    aggregate = {}
    for candidate, candidate_rows in rows.items():
        aggregate[candidate] = {}
        for relation in candidate_rows[0]["relations"]:
            values = [row["relations"][relation]["overall"]["cosine"] for row in candidate_rows]
            finite = [value for value in values if value is not None]
            aggregate[candidate][relation] = {
                "mean": None if not finite else float(np.mean(finite)),
                "sd": None if not finite else float(np.std(finite)),
                "values": [None if value is None else float(value) for value in values],
            }
    return aggregate


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new stage-4 adapter gradient-alignment directory")
    arrays, all_ids, data_hashes = training_data()
    if not set(FIT_CASE_IDS).issubset(set(all_ids)):
        raise ValueError("The gradient audit expects the fixed six-case fitting cohort")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    source_protocol = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    settings_protocol = json.loads(
        (ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/protocol.json").read_text(encoding="utf-8")
    )
    settings = settings_protocol["source_control_settings"]
    if source_protocol.get("data_sha256") != data_hashes:
        raise ValueError("Source protocol data snapshot does not match the fitting data")
    protocol = {
        "status": "written_before_hro_htf_stage4_adapter_gradient_alignment",
        "experiment": EXPERIMENT_NAME,
        "source_root": SOURCE_ROOT.relative_to(ROOT).as_posix(),
        "source_protocol": SOURCE_PROTOCOL.relative_to(ROOT).as_posix(),
        "seeds": list(SEEDS),
        "candidate_branches": CANDIDATES,
        "fit_case_ids": list(FIT_CASE_IDS),
        "data_sha256": data_hashes,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "source_checkpoint_sha256": {
            candidate: {str(seed): sha(_model_path(branch, seed)) for seed in SEEDS}
            for candidate, branch in CANDIDATES.items()
        },
        "source_code_sha256": {
            "examples/audit_hro_htf_stage4_adapter_gradient_alignment.py": sha(Path(__file__)),
            "examples/audit_hro_htf_mid_candidate_gradient_localization.py": sha(
                ROOT / "examples/audit_hro_htf_mid_candidate_gradient_localization.py"
            ),
        },
        "interpretation_limit": "Local fitting-cohort gradient alignment only. It does not establish causal attribution or authorize promotion.",
    }
    output.mkdir(parents=True)
    write(output / "protocol.json", protocol)
    rows = {candidate: [] for candidate in CANDIDATES}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, branch in CANDIDATES.items():
            for seed in SEEDS:
                row = _gradient_row(_model_path(branch, seed), fit_arrays, settings)
                row.update({"candidate": candidate, "seed": int(seed)})
                rows[candidate].append(row)
    result = {
        "status": "completed_hro_htf_stage4_adapter_gradient_alignment",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "candidate_promoted": False,
        "rows": rows,
        "aggregate": _aggregate(rows),
        "artifacts": {},
    }
    artifacts = {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name not in {"results.json"}
    }
    result["artifacts"] = artifacts
    write(output / "results.json", result)
    return {
        "status": result["status"],
        "candidates": len(CANDIDATES),
        "checkpoint_replays": len(CANDIDATES) * len(SEEDS),
        "fresh_solver_calls": 0,
    }


def assemble_existing(source: Path, output: Path) -> dict:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new assembled gradient-alignment directory")
    source_result = json.loads((source / "results.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    shutil.copy2(source / "protocol.json", output / "protocol.json")
    source_result["artifacts"] = {"protocol.json": sha(output / "protocol.json")}
    (output / "results.json").write_text(
        json.dumps(source_result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "status": "assembled_hro_htf_stage4_adapter_gradient_alignment",
        "source": source.relative_to(ROOT).as_posix(),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    for relative, expected in saved["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    arrays, all_ids, data_hashes = training_data()
    if protocol["data_sha256"] != data_hashes:
        raise ValueError("Training snapshot changed")
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    settings = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))["source_control_settings"]
    replay = {candidate: [] for candidate in CANDIDATES}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for candidate, branch in CANDIDATES.items():
            for seed in SEEDS:
                row = _gradient_row(_model_path(branch, seed), fit_arrays, settings)
                row.update({"candidate": candidate, "seed": int(seed)})
                replay[candidate].append(row)
    if not _numeric_close(replay, saved["rows"]):
        raise ValueError("Gradient replay differs from saved rows")
    if saved["fresh_solver_calls"] != 0 or saved["candidate_promoted"]:
        raise ValueError("Gradient audit cannot call the solver or promote a candidate")
    return {
        "status": "verified_hro_htf_stage4_adapter_gradient_alignment",
        "checkpoint_replays": len(CANDIDATES) * len(SEEDS),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--assemble-existing", type=Path)
    args = parser.parse_args()
    result = (
        verify(args.output)
        if args.verify_only
        else assemble_existing(args.assemble_existing, args.output)
        if args.assemble_existing is not None
        else run(args.output)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

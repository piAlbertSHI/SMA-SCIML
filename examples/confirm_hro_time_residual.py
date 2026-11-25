"""Prepare the matched three-seed confirmation for the time-gated HTF head."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS, _aggregate, _case_subset, _score
from .hro_protected_state_ablation import SEEDS
from .hro_spatial_ablation import _train_one
from .hro_temporal_profile_ablation import _temporal_score
from .hro_time_residual_screen import CANDIDATES
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


SELECTED = "fluid_time_residual_025"
DEFAULT = ROOT / "evidence/experiments/hro_time_residual_confirmation_20261126"


def run(output: Path = DEFAULT, updates: int = 200, batch_cases: int = 2, lr: float = 0.0003) -> dict[str, object]:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new time-residual confirmation directory")
    arrays, all_ids, hashes = training_data()
    fit_arrays = _case_subset(arrays, all_ids, FIT_CASE_IDS)
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_confirmation",
        "experiment": "hro_time_residual_confirmation_20261126",
        "selected_candidate": SELECTED,
        "selection_source": "evidence/experiments/hro_time_residual_screen_20261126/summary.json",
        "seeds": list(SEEDS),
        "updates_per_seed": updates,
        "batch_cases": batch_cases,
        "learning_rate": lr,
        "fit_case_ids": list(FIT_CASE_IDS),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "candidate_settings": CANDIDATES[SELECTED],
        "data_sha256": hashes,
        "source_sha256": {
            "examples/confirm_hro_time_residual.py": sha(Path(__file__).resolve()),
            "examples/hro_time_residual_screen.py": sha(ROOT / "examples/hro_time_residual_screen.py"),
            "examples/hro_spatial_ablation.py": sha(ROOT / "examples/hro_spatial_ablation.py"),
            "SciML/models/v13/hierarchical_operator.py": sha(ROOT / "SciML/models/v13/hierarchical_operator.py"),
        },
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "test_scores_computed": False,
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
    }
    write(output / "protocol.json", protocol)
    rows = []
    training_seconds = []
    started = time.perf_counter()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            destination = output / f"s{seed}"
            fit = _train_one(destination, fit_arrays, list(FIT_CASE_IDS), hashes,
                             SELECTED, seed, updates, batch_cases, lr,
                             settings_override=CANDIDATES[SELECTED])
            model = HierarchicalStateOperator.load(destination / "model.pt")
            validation = {
                "base": _score(model, validation_arrays, VALIDATION_CASE_IDS),
                "temporal": _temporal_score(model, validation_arrays),
            }
            write(destination / "validation.json", validation)
            rows.append(validation)
            training_seconds.append(float(fit["training_seconds"]))
    base_rows = {SELECTED: [row["base"] for row in rows]}
    aggregate = _aggregate(base_rows, SEEDS)[SELECTED]
    aggregate["temporal"] = {}
    for key in rows[0]["temporal"]:
        values = [row["temporal"][key] for row in rows]
        aggregate["temporal"][key] = {
            "mean": float(sum(values) / len(values)),
            "sd": float(torch.tensor(values, dtype=torch.float64).std(unbiased=True)),
            "seeds": list(SEEDS),
            "values": values,
        }
    summary = {
        "status": "completed_hro_time_residual_confirmation",
        "selected_candidate": SELECTED,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "test_scores_computed": False,
        "aggregate": aggregate,
        "training_seconds_by_seed": training_seconds,
        "total_training_seconds": float(sum(training_seconds)),
        "total_seconds": float(time.perf_counter() - started),
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "selected_candidate": SELECTED,
        "total_training_seconds": summary["total_training_seconds"],
        "total_seconds": summary["total_seconds"],
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }


def verify(output: Path = DEFAULT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"artifact hash mismatch: {relative}")
    arrays, all_ids, hashes = training_data()
    if protocol["data_sha256"] != hashes:
        raise ValueError("training snapshot checksum changed")
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    rows = []
    with threadpool_limits(limits=1):
        for seed in protocol["seeds"]:
            destination = output / f"s{seed}"
            model = HierarchicalStateOperator.load(destination / "model.pt")
            saved = json.loads((destination / "validation.json").read_text(encoding="utf-8"))
            replay = {
                "base": _score(model, validation_arrays, VALIDATION_CASE_IDS),
                "temporal": _temporal_score(model, validation_arrays),
            }
            if replay != saved:
                raise ValueError(f"validation replay mismatch: {seed}")
            rows.append(replay)
            training_protocol = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
            if training_protocol["training_case_ids"] != protocol["fit_case_ids"]:
                raise ValueError(f"training split mismatch: {seed}")
            if training_protocol["updates"] != protocol["updates_per_seed"]:
                raise ValueError(f"update budget mismatch: {seed}")
            if len(json.loads((destination / "history.json").read_text(encoding="utf-8"))) != protocol["updates_per_seed"]:
                raise ValueError(f"history length mismatch: {seed}")
    base_rows = {SELECTED: [row["base"] for row in rows]}
    aggregate = _aggregate(base_rows, protocol["seeds"])[SELECTED]
    aggregate["temporal"] = {}
    for key in rows[0]["temporal"]:
        values = [row["temporal"][key] for row in rows]
        aggregate["temporal"][key] = {
            "mean": float(sum(values) / len(values)),
            "sd": float(torch.tensor(values, dtype=torch.float64).std(unbiased=True)),
            "seeds": list(protocol["seeds"]),
            "values": values,
        }
    if aggregate != summary["aggregate"]:
        raise ValueError("aggregate replay mismatch")
    return {
        "status": "verified_hro_time_residual_confirmation",
        "checkpoint_replays": len(protocol["seeds"]),
        "scores_recomputed": True,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "test_scores_computed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--batch-cases", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output, args.updates, args.batch_cases, args.lr)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

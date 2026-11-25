"""Describe HRO ensemble spread against realized historical error.

This is a post-selection calibration diagnostic for the fluid-separated HRO
ensemble. It uses the existing internal validation cases and sealed test
cases, reports coverage and error--spread association, and leaves the WP6
engineering acceptance gate conservative because independent calibration and
new-design confirmation are still absent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import data
from .hro_internal_validation import VALIDATION_CASE_IDS, _case_subset
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hro_ensemble import HROEnsemble


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_ensemble_uncertainty_20261125"
SEEDS = (20261121, 20261122, 20261123)
CANDIDATE = "fluid_separated_balanced"


def _ensemble_output(ensemble: HROEnsemble, arrays: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    with torch.no_grad():
        output = ensemble(
            arrays["initial"], arrays["control"], 2,
            times=times, positions=positions,
        )
    return {key: output[key].cpu().numpy() for key in ("states", "states_std", "fields", "fields_std")}


def _case_metrics(prediction: dict[str, np.ndarray], truth: dict[str, np.ndarray], case_ids: list[str]) -> list[dict[str, object]]:
    rows = []
    state_error = prediction["states"] - truth["states"].numpy()
    field_error = prediction["fields"] - truth["fields"].numpy()
    for index, case_id in enumerate(case_ids):
        state_spread = prediction["states_std"][index]
        field_spread = prediction["fields_std"][index, :, :, 1:, :]
        state_residual = state_error[index]
        field_residual = field_error[index, :, :, 1:, :]
        rows.append({
            "case_id": str(case_id),
            "state_rmse": float(np.sqrt(np.mean(np.square(state_residual)))),
            "field_rmse": float(np.sqrt(np.mean(np.square(field_residual)))),
            "state_mean_std": float(np.mean(state_spread)),
            "field_mean_std": float(np.mean(field_spread)),
            "state_2sigma_coverage": float(np.mean(np.abs(state_residual) <= 2.0 * state_spread)),
            "field_2sigma_coverage": float(np.mean(np.abs(field_residual) <= 2.0 * field_spread)),
        })
    return rows


def _sealed_prediction(ensemble: HROEnsemble, d: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    state_mean: dict[tuple[int, int, int], np.ndarray] = {}
    state_std: dict[tuple[int, int, int], np.ndarray] = {}
    field_mean: dict[tuple[int, int, int], np.ndarray] = {}
    field_std: dict[tuple[int, int, int], np.ndarray] = {}
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    with torch.no_grad():
        for index in np.flatnonzero(d["split"] == "test"):
            result = ensemble(
                torch.tensor(d["initial"][index:index + 1]),
                torch.tensor(d["control"][index:index + 1]),
                int(d["cycles"][index]), times=times, positions=positions,
            )
            for key, mean, spread in zip(result["keys"], result["states"][0], result["states_std"][0]):
                state_mean[(int(index), int(key[0]), int(key[1]))] = mean.cpu().numpy()
                state_std[(int(index), int(key[0]), int(key[1]))] = spread.cpu().numpy()
            for key, mean, spread in zip(result["field_keys"], result["fields"][0], result["fields_std"][0]):
                field_mean[(int(index), int(key[0]), int(key[1]))] = mean.cpu().numpy()
                field_std[(int(index), int(key[0]), int(key[1]))] = spread.cpu().numpy()
    return {"state_mean": state_mean, "state_std": state_std, "field_mean": field_mean, "field_std": field_std}


def _sealed_metrics(ensemble: HROEnsemble, d: dict[str, np.ndarray]) -> list[dict[str, object]]:
    prediction = _sealed_prediction(ensemble, d)
    rows = []
    for index in np.flatnonzero(d["split"] == "test"):
        state_use = np.flatnonzero(d["case_index"] == index)
        state_error = np.stack([
            prediction["state_mean"][(int(index), int(cycle), int(stage))]
            for cycle, stage in zip(d["cycle"][state_use], d["stage"][state_use])
        ]) - d["after"][state_use]
        state_spread = np.stack([
            prediction["state_std"][(int(index), int(cycle), int(stage))]
            for cycle, stage in zip(d["cycle"][state_use], d["stage"][state_use])
        ])
        field_use = np.flatnonzero(d["field_case_index"] == index)
        field_error = np.stack([
            prediction["field_mean"][(int(index), int(cycle), int(stage))]
            for cycle, stage in zip(d["field_cycle"][field_use], d["field_stage"][field_use])
        ]) - d["field_truth"][field_use]
        field_spread = np.stack([
            prediction["field_std"][(int(index), int(cycle), int(stage))]
            for cycle, stage in zip(d["field_cycle"][field_use], d["field_stage"][field_use])
        ])
        field_error = field_error[:, :, 1:, :]
        field_spread = field_spread[:, :, 1:, :]
        rows.append({
            "case_id": str(d["case_ids"][index]),
            "cycle_count": int(d["cycles"][index]),
            "material": "recAS" if "_recas_" in str(d["case_ids"][index]).lower() else "recA",
            "state_rmse": float(np.sqrt(np.mean(np.square(state_error)))),
            "field_rmse": float(np.sqrt(np.mean(np.square(field_error)))),
            "state_mean_std": float(np.mean(state_spread)),
            "field_mean_std": float(np.mean(field_spread)),
            "state_2sigma_coverage": float(np.mean(np.abs(state_error) <= 2.0 * state_spread)),
            "field_2sigma_coverage": float(np.mean(np.abs(field_error) <= 2.0 * field_spread)),
        })
    return rows


def _correlation(rows: list[dict[str, object]], error_key: str, spread_key: str) -> float | None:
    if len(rows) < 3:
        return None
    errors = np.asarray([float(row[error_key]) for row in rows])
    spreads = np.asarray([float(row[spread_key]) for row in rows])
    if np.std(errors) == 0.0 or np.std(spreads) == 0.0:
        return None
    return float(np.corrcoef(errors, spreads)[0, 1])


def _summary(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "case_count": len(rows),
        "mean_state_rmse": float(np.mean([row["state_rmse"] for row in rows])),
        "mean_field_rmse": float(np.mean([row["field_rmse"] for row in rows])),
        "mean_state_std": float(np.mean([row["state_mean_std"] for row in rows])),
        "mean_field_std": float(np.mean([row["field_mean_std"] for row in rows])),
        "mean_state_2sigma_coverage": float(np.mean([row["state_2sigma_coverage"] for row in rows])),
        "mean_field_2sigma_coverage": float(np.mean([row["field_2sigma_coverage"] for row in rows])),
        "error_spread_correlation": {
            "state": _correlation(rows, "state_rmse", "state_mean_std"),
            "field": _correlation(rows, "field_rmse", "field_mean_std"),
        },
    }


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new HRO uncertainty audit directory")
    arrays, all_ids, hashes = training_data()
    validation_arrays = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    d, provenance = data()
    paths = [source / CANDIDATE / f"s{seed}" / "model.pt" for seed in SEEDS]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Selected ensemble checkpoint is incomplete")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_uncertainty_diagnostic",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source / "summary.json"),
        "checkpoint_sha256": {str(seed): sha(path) for seed, path in zip(SEEDS, paths)},
        "candidate": CANDIDATE,
        "seeds": list(SEEDS),
        "internal_validation_case_ids": list(VALIDATION_CASE_IDS),
        "sealed_test_case_ids": d["case_ids"][d["split"] == "test"].tolist(),
        "training_data_sha256": hashes,
        "state_snapshot_sha256": provenance["snapshot_sha256"],
        "selection_boundary": "The fluid-separated ensemble was selected before this uncertainty diagnostic",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        ensemble = HROEnsemble.load(paths)
        internal_prediction = _ensemble_output(ensemble, validation_arrays)
        internal_truth = {"states": validation_arrays["states"], "fields": validation_arrays["fields"]}
        internal_rows = _case_metrics(internal_prediction, internal_truth, list(VALIDATION_CASE_IDS))
        sealed_rows = _sealed_metrics(ensemble, d)
    report = {
        "status": "completed_hro_ensemble_uncertainty_diagnostic",
        "selection_boundary": protocol["selection_boundary"],
        "internal_validation": {"rows": internal_rows, "summary": _summary(internal_rows)},
        "sealed_test": {"rows": sealed_rows, "summary": _summary(sealed_rows)},
        "acceptance": {
            "independent_calibration_established": False,
            "unseen_domain_validation_established": False,
            "new_design_solver_confirmation": False,
            "engineering_acceptance_allowed": False,
            "interpretation": "Ensemble spread is retained as a descriptive risk signal. The two-case internal calibration and four-case historical test cohort do not establish an engineering uncertainty guarantee.",
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "artifacts": {
            path.relative_to(output).as_posix(): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write(output / "summary.json", report)
    return {
        "status": report["status"],
        "internal_case_count": len(internal_rows),
        "sealed_test_case_count": len(sealed_rows),
        "engineering_acceptance_allowed": False,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    if protocol["source"] != str(DEFAULT_SOURCE.relative_to(ROOT)).replace("\\", "/"):
        raise ValueError("Unexpected ensemble source")
    arrays, all_ids, hashes = training_data()
    if hashes != protocol["training_data_sha256"]:
        raise ValueError("Training snapshot changed")
    d, provenance = data()
    if provenance["snapshot_sha256"] != protocol["state_snapshot_sha256"]:
        raise ValueError("State snapshot changed")
    paths = [ROOT / protocol["source"] / CANDIDATE / f"s{seed}" / "model.pt" for seed in protocol["seeds"]]
    if {str(seed): sha(path) for seed, path in zip(protocol["seeds"], paths)} != protocol["checkpoint_sha256"]:
        raise ValueError("Ensemble checkpoint changed")
    validation_arrays = _case_subset(arrays, all_ids, protocol["internal_validation_case_ids"])
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        ensemble = HROEnsemble.load(paths)
        internal_prediction = _ensemble_output(ensemble, validation_arrays)
        replay_internal = _case_metrics(
            internal_prediction,
            {"states": validation_arrays["states"], "fields": validation_arrays["fields"]},
            list(protocol["internal_validation_case_ids"]),
        )
        replay_sealed = _sealed_metrics(ensemble, d)
    if replay_internal != summary["internal_validation"]["rows"]:
        raise ValueError("Internal uncertainty replay mismatch")
    if replay_sealed != summary["sealed_test"]["rows"]:
        raise ValueError("Sealed uncertainty replay mismatch")
    return {
        "status": "verified_hro_ensemble_uncertainty_diagnostic",
        "internal_case_count": len(replay_internal),
        "sealed_test_case_count": len(replay_sealed),
        "engineering_acceptance_allowed": summary["acceptance"]["engineering_acceptance_allowed"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

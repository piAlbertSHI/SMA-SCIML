"""Audit continuous-coordinate HRO decoding on regular and nonuniform grids.

The archived truth is available on a 101-point radial grid. This audit queries
the saved HRO ensemble on that grid, a uniform 51-point grid and a nonuniform
51-point grid, comparing each prediction with linear samples of the archived
truth. It is a coordinate-query diagnostic, not independent-grid validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import data
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hro_ensemble import HROEnsemble


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_coordinate_grid_transfer_20261126"
CANDIDATES = ("protected_state_control", "fluid_separated_balanced")
SEEDS = (20261121, 20261122, 20261123)
GRID_POSITIONS = {
    "grid101": np.linspace(0.0, 1.0, 101),
    "uniform51": np.linspace(0.0, 1.0, 51),
    "nonuniform51": np.linspace(0.0, 1.0, 51) ** 1.7,
}


def _checkpoint_paths(source: Path, candidate: str) -> list[Path]:
    return [source / candidate / f"s{seed}" / "model.pt" for seed in SEEDS]


def _predict_fields(ensemble: HROEnsemble, d: dict[str, np.ndarray], positions: np.ndarray) -> np.ndarray:
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    query_positions = torch.tensor(positions, dtype=torch.float64)
    field_map: dict[tuple[int, int, int], np.ndarray] = {}
    with torch.no_grad():
        for index in np.flatnonzero(d["split"] == "test"):
            result = ensemble(
                torch.tensor(d["initial"][index:index + 1]),
                torch.tensor(d["control"][index:index + 1]),
                int(d["cycles"][index]),
                times=times,
                positions=query_positions,
            )
            for key, value in zip(result["field_keys"], result["fields"][0]):
                field_map[(int(index), int(key[0]), int(key[1]))] = value.cpu().numpy()
    rows = []
    for case_index, cycle, stage in zip(
        d["field_case_index"], d["field_cycle"], d["field_stage"]
    ):
        rows.append(field_map[(int(case_index), int(cycle), int(stage))])
    prediction = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(prediction).all():
        raise ValueError("non-finite grid-transfer prediction")
    return prediction


def _interpolate_truth(truth: np.ndarray, positions: np.ndarray) -> np.ndarray:
    source = np.linspace(0.0, 1.0, truth.shape[-1])
    result = np.empty((*truth.shape[:-1], len(positions)), dtype=np.float64)
    for index in np.ndindex(truth.shape[:-1]):
        result[index] = np.interp(positions, source, truth[index])
    return result


def _rows(d: dict[str, np.ndarray], prediction: np.ndarray, positions: np.ndarray, grid_name: str, candidate: str) -> list[dict[str, object]]:
    truth = d["field_truth"]
    interpolated = _interpolate_truth(truth, positions)
    rows = []
    for index in range(len(truth)):
        error = prediction[index] - interpolated[index]
        future = error[:, 1:, :]
        entry = error[:, 0, :]
        case_id = str(d["case_ids"][d["field_case_index"][index]])
        rows.append({
            "candidate": candidate,
            "grid": grid_name,
            "case_id": case_id,
            "material": "recAS" if "_recas_" in case_id.lower() else "recA",
            "cycle": int(d["field_cycle"][index]),
            "stage": int(d["field_stage"][index]),
            "future_rmse_K": float(np.sqrt(np.mean(np.square(future)))),
            "entry_rmse_K": float(np.sqrt(np.mean(np.square(entry)))),
            "max_abs_future_K": float(np.max(np.abs(future))),
        })
    return rows


def _aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    result = {}
    for key in ("future_rmse_K", "entry_rmse_K", "max_abs_future_K"):
        values = np.asarray([row[key] for row in rows], dtype=float)
        result[key] = {"mean": float(values.mean()), "max": float(values.max())}
    result["case_count"] = len(rows)
    result["c3s4_by_material"] = {}
    for material in ("recA", "recAS"):
        selected = [row for row in rows if row["material"] == material and row["cycle"] == 3 and row["stage"] == 4]
        if selected:
            result["c3s4_by_material"][material] = {
                "case_count": len(selected),
                "future_rmse_K": float(np.mean([row["future_rmse_K"] for row in selected])),
                "entry_rmse_K": float(np.mean([row["entry_rmse_K"] for row in selected])),
            }
    return result


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new coordinate-grid transfer audit directory")
    d, provenance = data()
    selected_test = d["case_ids"][d["split"] == "test"].tolist()
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_coordinate_grid_audit",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source / "summary.json"),
        "state_snapshot_sha256": provenance["snapshot_sha256"],
        "candidates": list(CANDIDATES),
        "seeds": list(SEEDS),
        "grid_definitions": {name: values.tolist() for name, values in GRID_POSITIONS.items()},
        "test_case_ids": selected_test,
        "selection_boundary": "Coordinate grids were evaluated after the ensemble selection and were not used for model promotion",
        "independent_grid_truth": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    rows = []
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for candidate in CANDIDATES:
            paths = _checkpoint_paths(source, candidate)
            if not all(path.is_file() for path in paths):
                raise FileNotFoundError(f"missing checkpoint for {candidate}")
            ensemble = HROEnsemble.load(paths)
            for grid_name, positions in GRID_POSITIONS.items():
                rows.extend(_rows(d, _predict_fields(ensemble, d, positions), positions, grid_name, candidate))
    summary = {
        "status": "completed_hro_coordinate_grid_transfer_audit",
        "selection_boundary": protocol["selection_boundary"],
        "independent_grid_truth": False,
        "rows": rows,
        "aggregate": {
            f"{candidate}/{grid_name}": _aggregate([
                row for row in rows if row["candidate"] == candidate and row["grid"] == grid_name
            ])
            for candidate in CANDIDATES
            for grid_name in GRID_POSITIONS
        },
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
        "row_count": len(rows),
        "candidate_count": len(CANDIDATES),
        "grid_count": len(GRID_POSITIONS),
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
    if provenance["snapshot_sha256"] != protocol["state_snapshot_sha256"]:
        raise ValueError("State snapshot changed")
    rows = []
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for candidate in protocol["candidates"]:
            ensemble = HROEnsemble.load(_checkpoint_paths(ROOT / protocol["source"], candidate))
            for grid_name, positions in GRID_POSITIONS.items():
                rows.extend(_rows(d, _predict_fields(ensemble, d, positions), positions, grid_name, candidate))
    aggregate = {
        f"{candidate}/{grid_name}": _aggregate([
            row for row in rows if row["candidate"] == candidate and row["grid"] == grid_name
        ])
        for candidate in protocol["candidates"]
        for grid_name in GRID_POSITIONS
    }
    if rows != summary["rows"] or aggregate != summary["aggregate"]:
        raise ValueError("Coordinate-grid replay mismatch")
    return {
        "status": "verified_hro_coordinate_grid_transfer_audit",
        "row_count": len(rows),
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

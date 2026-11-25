"""Decompose selected HRO ensemble HTF field error by time and radius."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .formal_hierarchical import data, infer
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hro_ensemble import HROEnsemble


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_ensemble_htf_propagation_20261125"
CANDIDATES = ("protected_state_control", "fluid_separated_balanced")
SEEDS = (20261121, 20261122, 20261123)
TIME_EDGES = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])
RADIUS_EDGES = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _checkpoint_paths(source: Path, candidate: str) -> list[Path]:
    return [source / candidate / f"s{seed}" / "model.pt" for seed in SEEDS]


def _binned_rmse(
    error: np.ndarray,
    coordinates: np.ndarray,
    edges: np.ndarray,
    axis: int,
) -> list[float]:
    values = []
    for left, right in zip(edges[:-1], edges[1:]):
        selected = np.flatnonzero((coordinates >= left) & (coordinates < right))
        values.append(float(np.sqrt(np.mean(np.square(np.take(error, selected, axis=axis))))))
    return values


def _profile(prediction: np.ndarray, truth: np.ndarray) -> dict[str, object]:
    # prediction/truth are [field_channel, time, radius].
    error = prediction - truth
    time = np.linspace(0.0, 1.0, error.shape[1])
    radius = np.linspace(0.0, 1.0, error.shape[2])
    time_profile = np.sqrt(np.mean(np.square(error), axis=(0, 2)))
    radius_profile = np.sqrt(np.mean(np.square(error), axis=(0, 1)))
    late = time >= 0.7
    return {
        "time_fraction": time.tolist(),
        "time_profile_K": time_profile.tolist(),
        "radius_fraction": radius.tolist(),
        "radius_profile_K": radius_profile.tolist(),
        "time_bin_rmse_K": _binned_rmse(error, time, TIME_EDGES, axis=1),
        "radius_bin_rmse_K": _binned_rmse(error, radius, RADIUS_EDGES, axis=2),
        "peak_time_fraction": float(time[int(np.argmax(time_profile))]),
        "peak_time_rmse_K": float(np.max(time_profile)),
        "peak_radius_fraction": float(radius[int(np.argmax(radius_profile))]),
        "peak_radius_rmse_K": float(np.max(radius_profile)),
        "late_rmse_K": float(np.sqrt(np.mean(np.square(error[:, late, :])))),
        "entry_rmse_K": float(np.sqrt(np.mean(np.square(error[:, 0, :])))),
    }


def _case_rows(d: dict[str, np.ndarray], prediction: dict[str, np.ndarray], candidate: str) -> list[dict[str, object]]:
    fixed = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    rows = []
    for case_index in fixed:
        case_id = str(d["case_ids"][case_index])
        use = (
            (d["field_case_index"] == case_index)
            & (d["field_cycle"] == 3)
            & (d["field_stage"] == 4)
        )
        if int(use.sum()) != 1:
            raise ValueError(f"Expected one c3s4 field for {case_id}")
        row = {
            "candidate": candidate,
            "case_id": case_id,
            "material": _material(case_id),
            "profile": _profile(prediction["field"][use][0], d["field_truth"][use][0]),
        }
        rows.append(row)
    return rows


def _aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(row["material"], []).append(row)
    result = {}
    for material, material_rows in grouped.items():
        profiles = [row["profile"] for row in material_rows]
        result[material] = {
            "case_count": len(material_rows),
            "peak_time_rmse_K": float(np.mean([p["peak_time_rmse_K"] for p in profiles])),
            "peak_time_fraction": float(np.mean([p["peak_time_fraction"] for p in profiles])),
            "late_rmse_K": float(np.mean([p["late_rmse_K"] for p in profiles])),
            "entry_rmse_K": float(np.mean([p["entry_rmse_K"] for p in profiles])),
            "peak_radius_rmse_K": float(np.mean([p["peak_radius_rmse_K"] for p in profiles])),
        }
    return result


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new HTF propagation audit directory")
    d, provenance = data()
    selected_test = d["case_ids"][(d["split"] == "test") & (d["cycles"] == 3)]
    if len(selected_test) != 2:
        raise ValueError("Expected the two fixed three-cycle cases")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_htf_propagation_inference",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source / "summary.json"),
        "candidates": list(CANDIDATES),
        "seeds": list(SEEDS),
        "fixed_three_cycle_case_ids": selected_test.tolist(),
        "data_snapshot_sha256": provenance["snapshot_sha256"],
        "selection_boundary": "The fluid-separated ensemble was selected before this time-radius diagnostic",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    rows: list[dict[str, object]] = []
    with threadpool_limits(limits=1):
        for candidate in CANDIDATES:
            ensemble = HROEnsemble.load(_checkpoint_paths(source, candidate))
            rows.extend(_case_rows(d, infer(ensemble, d), candidate))
    summary = {
        "status": "completed_hro_ensemble_htf_time_radius_diagnostic",
        "selection_boundary": protocol["selection_boundary"],
        "rows": rows,
        "aggregate_by_candidate": {
            candidate: _aggregate([row for row in rows if row["candidate"] == candidate])
            for candidate in CANDIDATES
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
        "case_count": len(selected_test),
        "candidate_count": len(CANDIDATES),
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
    source = ROOT / protocol["source"]
    rows: list[dict[str, object]] = []
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            rows.extend(_case_rows(d, infer(HROEnsemble.load(_checkpoint_paths(source, candidate)), d), candidate))
    aggregate = {
        candidate: _aggregate([row for row in rows if row["candidate"] == candidate])
        for candidate in protocol["candidates"]
    }
    if rows != summary["rows"] or aggregate != summary["aggregate_by_candidate"]:
        raise ValueError("HTF propagation replay mismatch")
    return {
        "status": "verified_hro_ensemble_htf_time_radius_diagnostic",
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

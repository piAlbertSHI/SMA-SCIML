"""Trace HTF field and state errors across exchange stages and cycles.

This is a read-only audit of already saved HRO checkpoints.  It keeps the two
fixed three-cycle cases separate by material and reports the complete causal
exchange sequence before the c3s4 endpoint.  No physical solver or training is
called.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .formal_hierarchical import data, infer
from .multicycle_multistep import ROOT, write
from SciML.models.v12.learning_historical_rollout import BLOCKS
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hro_ensemble import HROEnsemble


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_fluid_head_confirmation_20261124"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_stage_propagation_20261126_r1"
CANDIDATES = ("protected_state_control", "fluid_separated_balanced")
SEEDS = (20261121, 20261122, 20261123)
EXCHANGE_STAGES = (2, 4)
TIME_EDGES = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])
RADIUS_EDGES = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])
FIELD_CHANNELS = ("sma", "htf")
HTF_CHANNEL_INDEX = FIELD_CHANNELS.index("htf")


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _checkpoint_paths(source: Path, candidate: str) -> list[Path]:
    return [source / candidate / f"s{seed}" / "model.pt" for seed in SEEDS]


def _binned_rmse(error: np.ndarray, coordinates: np.ndarray, edges: np.ndarray, axis: int) -> list[float]:
    values = []
    for left, right in zip(edges[:-1], edges[1:]):
        selected = np.flatnonzero((coordinates >= left) & (coordinates < right))
        values.append(float(np.sqrt(np.mean(np.square(np.take(error, selected, axis=axis))))))
    return values


def _profile(error: np.ndarray) -> dict[str, object]:
    """Summarize one HTF error tensor with shape [time, radius]."""
    if error.ndim != 2 or not np.isfinite(error).all():
        raise ValueError("Expected a finite [time, radius] error tensor")
    time = np.linspace(0.0, 1.0, error.shape[0])
    radius = np.linspace(0.0, 1.0, error.shape[1])
    time_profile = np.sqrt(np.mean(np.square(error), axis=1))
    radius_profile = np.sqrt(np.mean(np.square(error), axis=0))
    late = time >= 0.7
    future = time > 0.0
    return {
        "time_profile_K": time_profile.tolist(),
        "radius_profile_K": radius_profile.tolist(),
        "time_bin_rmse_K": _binned_rmse(error, time, TIME_EDGES, axis=0),
        "radius_bin_rmse_K": _binned_rmse(error, radius, RADIUS_EDGES, axis=1),
        "entry_rmse_K": float(np.sqrt(np.mean(np.square(error[0])))),
        "future_rmse_K": float(np.sqrt(np.mean(np.square(error[future])))),
        "late_rmse_K": float(np.sqrt(np.mean(np.square(error[late])))),
        "peak_time_fraction": float(time[int(np.argmax(time_profile))]),
        "peak_time_rmse_K": float(np.max(time_profile)),
        "peak_radius_fraction": float(radius[int(np.argmax(radius_profile))]),
        "peak_radius_rmse_K": float(np.max(radius_profile)),
        "late_to_future_ratio": float(
            np.sqrt(np.mean(np.square(error[late]))) /
            max(np.sqrt(np.mean(np.square(error[future]))), np.finfo(float).eps)
        ),
    }


def _htf_field_error(
    predicted_fields: np.ndarray,
    truth_fields: np.ndarray,
    field_index: int,
) -> np.ndarray:
    """Select the HTF error from matching [field, channel, time, radius] arrays."""
    predicted_fields = np.asarray(predicted_fields)
    truth_fields = np.asarray(truth_fields)
    if predicted_fields.shape != truth_fields.shape or predicted_fields.ndim != 4:
        raise ValueError("Expected matching [field, channel, time, radius] arrays")
    if predicted_fields.shape[1] != len(FIELD_CHANNELS):
        raise ValueError("Expected field channels ordered as SMA then HTF")
    if not 0 <= field_index < predicted_fields.shape[0]:
        raise IndexError("Field index is out of range")
    return (
        predicted_fields[field_index, HTF_CHANNEL_INDEX]
        - truth_fields[field_index, HTF_CHANNEL_INDEX]
    )


def _lookup_keys(d: dict[str, np.ndarray]) -> tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], int]]:
    test_case_rows = np.flatnonzero(d["split"][d["case_index"]] == "test")
    state_lookup = {
        (int(d["case_index"][row]), int(d["cycle"][row]), int(d["stage"][row])): index
        for index, row in enumerate(test_case_rows)
    }
    field_lookup = {
        (int(case_index), int(cycle), int(stage)): index
        for index, (case_index, cycle, stage) in enumerate(
            zip(d["field_case_index"], d["field_cycle"], d["field_stage"])
        )
    }
    return state_lookup, field_lookup


def _stage_row(
    d: dict[str, np.ndarray],
    prediction: dict[str, np.ndarray],
    state_lookup: dict[tuple[int, int, int], int],
    field_lookup: dict[tuple[int, int, int], int],
    case_index: int,
    cycle: int,
    stage: int,
    candidate: str,
    case_id: str,
) -> dict[str, object]:
    field_index = field_lookup[(case_index, cycle, stage)]
    field_error = _htf_field_error(prediction["field"], d["field_truth"], field_index)
    state_index = state_lookup[(case_index, cycle, stage)]
    state_block = "htf2_K" if stage == 2 else "htf4_K"
    state_slice = BLOCKS[state_block]
    state_error = prediction["state"][state_index, state_slice] - d["after"][state_index, state_slice]
    return {
        "candidate": candidate,
        "case_id": case_id,
        "material": _material(case_id),
        "cycle": cycle,
        "stage": stage,
        "state_block": state_block,
        "state_rmse_K": float(np.sqrt(np.mean(np.square(state_error)))),
        "field": _profile(field_error),
    }


def _aggregate_stage(rows: list[dict[str, object]]) -> dict[str, object]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(f"c{row['cycle']}s{row['stage']}", []).append(row)
    result = {}
    for key, stage_rows in grouped.items():
        result[key] = {
            "case_count": len(stage_rows),
            "materials": sorted({row["material"] for row in stage_rows}),
            "state_rmse_K_mean": float(np.mean([row["state_rmse_K"] for row in stage_rows])),
            "entry_rmse_K_mean": float(np.mean([row["field"]["entry_rmse_K"] for row in stage_rows])),
            "future_rmse_K_mean": float(np.mean([row["field"]["future_rmse_K"] for row in stage_rows])),
            "late_rmse_K_mean": float(np.mean([row["field"]["late_rmse_K"] for row in stage_rows])),
            "peak_time_fraction_mean": float(np.mean([row["field"]["peak_time_fraction"] for row in stage_rows])),
            "peak_radius_fraction_mean": float(np.mean([row["field"]["peak_radius_fraction"] for row in stage_rows])),
        }
    return result


def _material_trace(rows: list[dict[str, object]], material: str) -> dict[str, object]:
    selected = [row for row in rows if row["material"] == material]
    selected.sort(key=lambda row: (row["cycle"], row["stage"]))
    if not selected:
        raise ValueError(f"No rows for material {material}")
    return {
        "material": material,
        "sequence": [
            {
                "stage_key": f"c{row['cycle']}s{row['stage']}",
                "state_rmse_K": row["state_rmse_K"],
                "entry_rmse_K": row["field"]["entry_rmse_K"],
                "future_rmse_K": row["field"]["future_rmse_K"],
                "late_rmse_K": row["field"]["late_rmse_K"],
                "peak_time_fraction": row["field"]["peak_time_fraction"],
                "peak_radius_fraction": row["field"]["peak_radius_fraction"],
            }
            for row in selected
        ],
        "c3s4_minus_c2s4_late_rmse_K": float(
            selected[-1]["field"]["late_rmse_K"] -
            next(row for row in selected if row["cycle"] == 2 and row["stage"] == 4)["field"]["late_rmse_K"]
        ),
    }


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new HTF stage propagation audit directory")
    d, provenance = data()
    fixed_test = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    if len(fixed_test) != 2:
        raise ValueError("Expected the two fixed three-cycle cases")
    state_lookup, field_lookup = _lookup_keys(d)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_htf_stage_propagation_inference",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(source / "summary.json"),
        "candidates": list(CANDIDATES),
        "seeds": list(SEEDS),
        "exchange_stages": list(EXCHANGE_STAGES),
        "fixed_three_cycle_case_ids": d["case_ids"][fixed_test].tolist(),
        "data_snapshot_sha256": provenance["snapshot_sha256"],
        "selection_boundary": "This audit reads the previously selected fluid-separated and protected-state ensembles without changing selection.",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    write(output / "protocol.json", protocol)
    rows: list[dict[str, object]] = []
    with threadpool_limits(limits=1):
        for candidate in CANDIDATES:
            ensemble = HROEnsemble.load(_checkpoint_paths(source, candidate))
            prediction = infer(ensemble, d)
            for case_index in fixed_test:
                case_id = str(d["case_ids"][case_index])
                for cycle in (1, 2, 3):
                    for stage in EXCHANGE_STAGES:
                        rows.append(_stage_row(d, prediction, state_lookup, field_lookup,
                                               int(case_index), cycle, stage, candidate, case_id))
    summary = {
        "status": "completed_hro_htf_stage_propagation_audit",
        "selection_boundary": protocol["selection_boundary"],
        "rows": rows,
        "aggregate_by_candidate": {
            candidate: _aggregate_stage([row for row in rows if row["candidate"] == candidate])
            for candidate in CANDIDATES
        },
        "material_traces": {
            candidate: {
                material: _material_trace(
                    [row for row in rows if row["candidate"] == candidate], material
                )
                for material in ("recA", "recAS")
            }
            for candidate in CANDIDATES
        },
        "comparison": {
            material: {
                stage_key: {
                    "late_rmse_change_fraction": float(
                        summary_value["late_rmse_K_mean"] /
                        max(control_value["late_rmse_K_mean"], np.finfo(float).eps) - 1.0
                    ),
                    "entry_rmse_change_fraction": float(
                        summary_value["entry_rmse_K_mean"] /
                        max(control_value["entry_rmse_K_mean"], np.finfo(float).eps) - 1.0
                    ),
                }
                for stage_key, summary_value in {
                    key: value for key, value in _aggregate_stage(
                        [row for row in rows if row["candidate"] == "fluid_separated_balanced" and row["material"] == material]
                    ).items()
                }.items()
                for control_value in [
                    _aggregate_stage(
                        [row for row in rows if row["candidate"] == "protected_state_control" and row["material"] == material]
                    )[stage_key]
                ]
            }
            for material in ("recA", "recAS")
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
        "fixed_case_count": len(fixed_test),
        "fresh_training_calls": 0,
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
    fixed_test = np.flatnonzero((d["split"] == "test") & (d["cycles"] == 3))
    if d["case_ids"][fixed_test].tolist() != protocol["fixed_three_cycle_case_ids"]:
        raise ValueError("Fixed test cohort changed")
    state_lookup, field_lookup = _lookup_keys(d)
    rows: list[dict[str, object]] = []
    with threadpool_limits(limits=1):
        for candidate in protocol["candidates"]:
            source = ROOT / protocol["source"]
            prediction = infer(HROEnsemble.load(_checkpoint_paths(source, candidate)), d)
            for case_index in fixed_test:
                case_id = str(d["case_ids"][case_index])
                for cycle in (1, 2, 3):
                    for stage in protocol["exchange_stages"]:
                        rows.append(_stage_row(d, prediction, state_lookup, field_lookup,
                                               int(case_index), int(cycle), int(stage), candidate, case_id))
    aggregate = {
        candidate: _aggregate_stage([row for row in rows if row["candidate"] == candidate])
        for candidate in protocol["candidates"]
    }
    traces = {
        candidate: {
            material: _material_trace([row for row in rows if row["candidate"] == candidate], material)
            for material in ("recA", "recAS")
        }
        for candidate in protocol["candidates"]
    }
    if rows != summary["rows"] or aggregate != summary["aggregate_by_candidate"] or traces != summary["material_traces"]:
        raise ValueError("HTF stage propagation replay mismatch")
    return {
        "status": "verified_hro_htf_stage_propagation_audit",
        "row_count": len(rows),
        "stage_count_per_candidate": len(rows) // len(protocol["candidates"]),
        "fresh_training_calls": 0,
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

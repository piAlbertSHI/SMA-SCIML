"""Attribute late-time material-field regressions in the saved HRO screen.

The audit replays the three saved global late-time candidates on the fixed
two-case internal validation split. It reports stage, time-bin and radial-bin
errors relative to the protected-state control. No fitting or physical solver
call is performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .hro_internal_validation import VALIDATION_CASE_IDS, _case_subset, _material, _predict
from .hro_protected_state_ablation import SEEDS
from .multicycle_multistep import ROOT, write
from .train_hierarchical import training_data
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_SOURCE = ROOT / "evidence/experiments/hro_temporal_profile_screening_20261126_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_temporal_profile_failure_attribution_20261127_r1"
CANDIDATES = (
    "protected_state_control",
    "protected_state_late_light",
    "protected_state_late_moderate",
)
STAGE_LABELS = ("c1s2", "c1s4", "c2s2", "c2s4")
CHANNELS = {"sma": 0, "htf": 1}
TIME_EDGES = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])
RADIUS_EDGES = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _bins(values: np.ndarray, coordinates: np.ndarray, edges: np.ndarray, axis: int) -> list[float]:
    result = []
    for left, right in zip(edges[:-1], edges[1:]):
        selected = np.flatnonzero((coordinates >= left) & (coordinates < right))
        result.append(_rmse(np.take(values, selected, axis=axis)))
    return result


def _time_radius(values: np.ndarray) -> list[list[float]]:
    time = np.linspace(0.0, 1.0, values.shape[1])
    radius = np.linspace(0.0, 1.0, values.shape[2])
    return [
        [
            _rmse(
                values[
                    :,
                    np.flatnonzero((time >= t_left) & (time < t_right)),
                    :,
                ][:, :, np.flatnonzero((radius >= r_left) & (radius < r_right))]
            )
            for r_left, r_right in zip(RADIUS_EDGES[:-1], RADIUS_EDGES[1:])
        ]
        for t_left, t_right in zip(TIME_EDGES[:-1], TIME_EDGES[1:])
    ]


def _profile(values: np.ndarray) -> dict[str, object]:
    """Summarize a [stage, time, radius] error tensor."""
    if values.shape != (len(STAGE_LABELS), 50, 101) or not np.isfinite(values).all():
        raise ValueError(f"Expected finite error tensor with shape {(len(STAGE_LABELS), 50, 101)}")
    time = np.linspace(0.0, 1.0, values.shape[1])
    future = time > 0.0
    late = time >= 0.7
    return {
        "stage_entry_rmse_K": [_rmse(stage[:1, :]) for stage in values],
        "stage_future_rmse_K": [_rmse(stage[future, :]) for stage in values],
        "stage_late_rmse_K": [_rmse(stage[late, :]) for stage in values],
        "time_bin_rmse_K": _bins(values, time, TIME_EDGES, axis=1),
        "radius_bin_rmse_K": _bins(values, np.linspace(0.0, 1.0, values.shape[2]), RADIUS_EDGES, axis=2),
        "time_radius_rmse_K": _time_radius(values),
        "future_rmse_K": _rmse(values[:, future, :]),
        "late_rmse_K": _rmse(values[:, late, :]),
    }


def _checkpoint(source: Path, candidate: str, seed: int) -> Path:
    return source / candidate / f"s{seed}" / "model.pt"


def _aggregate(
    rows: list[dict[str, object]],
    candidates: tuple[str, ...] = CANDIDATES,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, object]:
    result: dict[str, object] = {}
    for candidate in candidates:
        result[candidate] = {}
        for material in ("recA", "recAS"):
            result[candidate][material] = {}
            selected = [row for row in rows if row["candidate"] == candidate and row["material"] == material]
            if len(selected) != len(seeds):
                raise ValueError(f"Expected one row per seed for {candidate}/{material}")
            for channel in CHANNELS:
                profiles = [row["channels"][channel] for row in selected]
                aggregate: dict[str, object] = {}
                for key in profiles[0]:
                    values = np.asarray([profile[key] for profile in profiles], dtype=float)
                    aggregate[key] = np.mean(values, axis=0).tolist()
                aggregate["seed_values"] = {
                    key: [profile[key] for profile in profiles]
                    for key in profiles[0]
                }
                result[candidate][material][channel] = aggregate
    return result


def _comparison(
    aggregate: dict[str, object],
    candidates: tuple[str, ...] = CANDIDATES,
) -> dict[str, object]:
    control = aggregate["protected_state_control"]
    comparison: dict[str, object] = {}
    for candidate in candidates:
        if candidate == "protected_state_control":
            continue
        comparison[candidate] = {}
        for material in ("recA", "recAS"):
            comparison[candidate][material] = {}
            for channel in CHANNELS:
                candidate_profile = aggregate[candidate][material][channel]
                control_profile = control[material][channel]
                delta = np.asarray(candidate_profile["time_radius_rmse_K"]) - np.asarray(control_profile["time_radius_rmse_K"])
                comparison[candidate][material][channel] = {
                    "future_change_fraction": float(candidate_profile["future_rmse_K"] / control_profile["future_rmse_K"] - 1.0),
                    "late_change_fraction": float(candidate_profile["late_rmse_K"] / control_profile["late_rmse_K"] - 1.0),
                    "time_radius_delta_K": delta.tolist(),
                    "max_positive_delta_K": float(np.max(delta)),
                    "max_positive_delta_time_bin": int(np.unravel_index(np.argmax(delta), delta.shape)[0]),
                    "max_positive_delta_radius_bin": int(np.unravel_index(np.argmax(delta), delta.shape)[1]),
                }
    return comparison


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new temporal-profile failure attribution directory")
    source_protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    if tuple(source_protocol["validation_case_ids"]) != VALIDATION_CASE_IDS:
        raise ValueError("Validation split does not match the fixed internal split")
    candidates = tuple(source_protocol["candidates"])
    seeds = tuple(source_protocol["seeds"])
    if "protected_state_control" not in candidates or not seeds:
        raise ValueError("Source protocol must include the protected-state control and at least one seed")
    arrays, case_ids, hashes = training_data()
    if hashes != source_protocol["data_sha256"]:
        raise ValueError("Training snapshot checksum changed")
    validation_arrays = _case_subset(arrays, case_ids, VALIDATION_CASE_IDS)
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_temporal_profile_failure_attribution",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_protocol_sha256": sha(source / "protocol.json"),
        "source_summary_sha256": sha(source / "summary.json"),
        "candidates": list(candidates),
        "seeds": list(seeds),
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "stage_labels": list(STAGE_LABELS),
        "data_sha256": hashes,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
        "source_sha256": sha(Path(__file__)),
    }
    write(output / "protocol.json", protocol)
    rows: list[dict[str, object]] = []
    with threadpool_limits(limits=1):
        for candidate in candidates:
            for seed in seeds:
                model = HierarchicalStateOperator.load(_checkpoint(source, candidate, seed))
                prediction = _predict(model, validation_arrays, VALIDATION_CASE_IDS)
                truth = validation_arrays["fields"].numpy()
                for case_index, case_id in enumerate(VALIDATION_CASE_IDS):
                    material = _material(case_id)
                    rows.append({
                        "candidate": candidate,
                        "seed": seed,
                        "case_id": case_id,
                        "material": material,
                        "channels": {
                            channel: _profile(
                                prediction["fields"][case_index, :, channel_index] - truth[case_index, :, channel_index]
                            )
                            for channel, channel_index in CHANNELS.items()
                        },
                    })
    aggregate = _aggregate(rows, candidates, seeds)
    report = {
        "status": "completed_hro_temporal_profile_failure_attribution",
        "source": protocol["source"],
        "validation_case_ids": list(VALIDATION_CASE_IDS),
        "stage_labels": list(STAGE_LABELS),
        "rows": rows,
        "aggregate": aggregate,
        "comparison_to_control": _comparison(aggregate, candidates),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "row_count": len(rows),
        "candidate_count": len(CANDIDATES),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    report = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_hro_temporal_profile_failure_attribution":
        raise ValueError("Unexpected failure-attribution status")
    if protocol["fresh_training_calls"] != 0 or protocol["fresh_solver_calls"] != 0:
        raise ValueError("Protocol records unexpected fresh computation")
    if report["fresh_training_calls"] != 0 or report["fresh_solver_calls"] != 0:
        raise ValueError("Audit records unexpected fresh computation")
    if report["validation_case_ids"] != protocol["validation_case_ids"]:
        raise ValueError("Validation case provenance mismatch")
    recorded_source_sha = protocol.get("source_sha256")
    if recorded_source_sha is not None and sha(Path(__file__)) != recorded_source_sha:
        raise ValueError("Failure-attribution implementation changed")
    arrays, case_ids, hashes = training_data()
    if hashes != protocol["data_sha256"]:
        raise ValueError("Training snapshot checksum changed")
    source = ROOT / protocol["source"]
    if sha(source / "protocol.json") != protocol["source_protocol_sha256"] or sha(source / "summary.json") != protocol["source_summary_sha256"]:
        raise ValueError("Source experiment changed")
    validation_arrays = _case_subset(arrays, case_ids, protocol["validation_case_ids"])
    rows: list[dict[str, object]] = []
    with threadpool_limits(limits=1):
        candidates = tuple(protocol["candidates"])
        seeds = tuple(protocol["seeds"])
        for candidate in candidates:
            for seed in seeds:
                model = HierarchicalStateOperator.load(_checkpoint(source, candidate, seed))
                prediction = _predict(model, validation_arrays, protocol["validation_case_ids"])
                truth = validation_arrays["fields"].numpy()
                for case_index, case_id in enumerate(protocol["validation_case_ids"]):
                    rows.append({
                        "candidate": candidate,
                        "seed": seed,
                        "case_id": case_id,
                        "material": _material(case_id),
                        "channels": {
                            channel: _profile(
                                prediction["fields"][case_index, :, channel_index] - truth[case_index, :, channel_index]
                            )
                            for channel, channel_index in CHANNELS.items()
                        },
                    })
    aggregate = _aggregate(rows, candidates, seeds)
    if rows != report["rows"] or aggregate != report["aggregate"] or _comparison(aggregate, candidates) != report["comparison_to_control"]:
        raise ValueError("Temporal-profile failure attribution replay mismatch")
    return {
        "status": "verified_hro_temporal_profile_failure_attribution",
        "row_count": len(rows),
        "candidate_count": len(protocol["candidates"]),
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

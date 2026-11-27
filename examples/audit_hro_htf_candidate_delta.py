"""Localize HTF-candidate error changes on the saved historical test replay.

The audit consumes predictions already produced by the HTF post-selection
replay. It reports time- and radius-resolved RMSE deltas for the fixed
three-cycle fields and makes no training, inference, solver, or test-cohort
selection call.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, data, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_candidate_delta_20261127_r1"
SEEDS = (20261121, 20261122, 20261123)
RUNS = {
    "ordinary_continuation": ROOT / "evidence/local_studies/hro_htf_postselection_three_cycle_20261127_r1/ordinary_continuation",
    "selected_htf": ROOT / "evidence/local_studies/hro_htf_postselection_three_cycle_20261127_r1/selected_htf",
}
CHANNELS = {"SMA": 0, "HTF": 1}


def _rmse_over_axes(error: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    return np.sqrt(np.mean(np.square(error), axis=axes))


def _top_entries(values: np.ndarray, labels: list[float], largest: bool, count: int = 5) -> list[dict]:
    flat = np.asarray(values).reshape(-1)
    indices = np.argsort(flat)
    if largest:
        indices = indices[::-1]
    entries = []
    for index in indices[:count]:
        entries.append({"label": float(labels[int(index)]), "delta_K": float(flat[int(index)])})
    return entries


def _case_rows(d: dict) -> list[int]:
    rows = np.flatnonzero(
        (d["field_case_index"] >= 0)
        & (d["field_cycle"] == 3)
        & np.isin(d["field_stage"], [2, 4])
    )
    if len(rows) != 4:
        raise ValueError(f"Expected four fixed three-cycle field rows, found {len(rows)}")
    return rows.tolist()


def _load_predictions(root: Path, seed: int) -> dict[str, np.ndarray]:
    path = root / f"s{seed}/test_predictions.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _analyze(d: dict) -> dict:
    rows = _case_rows(d)
    times = np.linspace(0.0, 1.0, d["field_truth"].shape[2]).tolist()
    positions = np.linspace(0.0, 1.0, d["field_truth"].shape[3]).tolist()
    per_seed = []
    for seed in SEEDS:
        reference = _load_predictions(RUNS["ordinary_continuation"], seed)
        candidate = _load_predictions(RUNS["selected_htf"], seed)
        if reference["field"].shape != d["field_truth"].shape:
            raise ValueError("Reference field prediction shape does not match the snapshot")
        if candidate["field"].shape != d["field_truth"].shape:
            raise ValueError("Candidate field prediction shape does not match the snapshot")
        seed_rows = []
        for row in rows:
            case_index = int(d["field_case_index"][row])
            cycle = int(d["field_cycle"][row])
            stage = int(d["field_stage"][row])
            case_id = str(d["case_ids"][case_index])
            entry = {
                "row": row,
                "case_id": case_id,
                "cycle": cycle,
                "stage": stage,
                "channels": {},
            }
            for channel_name, channel in CHANNELS.items():
                truth = d["field_truth"][row, channel]
                reference_error = reference["field"][row, channel] - truth
                candidate_error = candidate["field"][row, channel] - truth
                reference_time = _rmse_over_axes(reference_error, (1,))
                candidate_time = _rmse_over_axes(candidate_error, (1,))
                reference_position = _rmse_over_axes(reference_error, (0,))
                candidate_position = _rmse_over_axes(candidate_error, (0,))
                time_delta = candidate_time - reference_time
                position_delta = candidate_position - reference_position
                entry["channels"][channel_name] = {
                    "reference_rmse_K": float(_rmse_over_axes(reference_error, (0, 1))),
                    "candidate_rmse_K": float(_rmse_over_axes(candidate_error, (0, 1))),
                    "relative_change": float(
                        _rmse_over_axes(candidate_error, (0, 1)) /
                        _rmse_over_axes(reference_error, (0, 1)) - 1.0
                    ),
                    "time": {
                        "reference_rmse_K": reference_time.tolist(),
                        "candidate_rmse_K": candidate_time.tolist(),
                        "delta_K": time_delta.tolist(),
                        "top_regressions": _top_entries(time_delta, times, True),
                        "top_improvements": _top_entries(time_delta, times, False),
                    },
                    "position": {
                        "reference_rmse_K": reference_position.tolist(),
                        "candidate_rmse_K": candidate_position.tolist(),
                        "delta_K": position_delta.tolist(),
                        "top_regressions": _top_entries(position_delta, positions, True),
                        "top_improvements": _top_entries(position_delta, positions, False),
                    },
                }
            seed_rows.append(entry)
        per_seed.append({"seed": seed, "rows": seed_rows})

    aggregate = {}
    for row in rows:
        case_index = int(d["field_case_index"][row])
        key = f"c3s{int(d['field_stage'][row])}_{'recAS' if '_recas_' in str(d['case_ids'][case_index]).lower() else 'recA'}"
        aggregate[key] = {"cycle": 3, "stage": int(d["field_stage"][row]), "channels": {}}
        seed_entries = [item["rows"][rows.index(row)] for item in per_seed]
        for channel_name in CHANNELS:
            channel_entries = [item["channels"][channel_name] for item in seed_entries]
            reference_time = np.mean([
                item["time"]["reference_rmse_K"] for item in channel_entries
            ], axis=0)
            candidate_time = np.mean([
                item["time"]["candidate_rmse_K"] for item in channel_entries
            ], axis=0)
            reference_position = np.mean([
                item["position"]["reference_rmse_K"] for item in channel_entries
            ], axis=0)
            candidate_position = np.mean([
                item["position"]["candidate_rmse_K"] for item in channel_entries
            ], axis=0)
            time_delta = candidate_time - reference_time
            position_delta = candidate_position - reference_position
            aggregate[key]["channels"][channel_name] = {
                "reference_rmse_K": float(np.mean([item["reference_rmse_K"] for item in channel_entries])),
                "candidate_rmse_K": float(np.mean([item["candidate_rmse_K"] for item in channel_entries])),
                "relative_change": float(np.mean([item["relative_change"] for item in channel_entries])),
                "time": {
                    "times": times,
                    "delta_K": time_delta.tolist(),
                    "max_regression": {
                        "time": float(times[int(np.argmax(time_delta))]),
                        "delta_K": float(np.max(time_delta)),
                    },
                    "max_improvement": {
                        "time": float(times[int(np.argmin(time_delta))]),
                        "delta_K": float(np.min(time_delta)),
                    },
                },
                "position": {
                    "positions": positions,
                    "delta_K": position_delta.tolist(),
                    "max_regression": {
                        "position": float(positions[int(np.argmax(position_delta))]),
                        "delta_K": float(np.max(position_delta)),
                    },
                    "max_improvement": {
                        "position": float(positions[int(np.argmin(position_delta))]),
                        "delta_K": float(np.min(position_delta)),
                    },
                },
            }
    return {"per_seed": per_seed, "aggregate": aggregate}


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new HTF candidate-delta audit directory")
    d, provenance = data()
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_candidate_delta_audit",
        "experiment": "hro_htf_candidate_delta_20261127_r1",
        "runs": {name: path.relative_to(ROOT).as_posix() for name, path in RUNS.items()},
        "seeds": list(SEEDS),
        "field_rows": _case_rows(d),
        "channels": CHANNELS,
        "data_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "data_provenance_sha256": provenance["snapshot_sha256"],
        "fresh_training_calls": 0,
        "fresh_inference_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    write(output / "protocol.json", protocol)
    analysis = _analyze(d)
    write(output / "analysis.json", analysis)
    summary = {
        "status": "completed_hro_htf_candidate_delta_audit",
        "fresh_training_calls": 0,
        "fresh_inference_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
        "artifacts": {
            "protocol.json": sha(output / "protocol.json"),
            "analysis.json": sha(output / "analysis.json"),
        },
    }
    write(output / "summary.json", summary)
    return summary


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    for name, expected in summary["artifacts"].items():
        if sha(output / name) != expected:
            raise ValueError(f"Artifact hash mismatch: {name}")
    d, provenance = data()
    if sha(ROOT / "data/historical12_state.npz") != protocol["data_snapshot_sha256"]:
        raise ValueError("Historical data snapshot changed")
    replay = _analyze(d)
    if replay != analysis:
        raise ValueError("Candidate delta analysis did not reproduce exactly")
    return {
        "status": "verified_hro_htf_candidate_delta_audit",
        "fixed_three_cycle_rows": len(protocol["field_rows"]),
        "fresh_training_calls": 0,
        "fresh_inference_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

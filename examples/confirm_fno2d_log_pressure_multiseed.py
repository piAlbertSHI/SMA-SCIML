"""Run a three-seed, paired follow-up of the exploratory FNO2D pressure transform.

This remains a post-hoc sensitivity study on the frozen 37-condition training
role. It is not an independent validation or model-promotion experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from threadpoolctl import threadpool_limits

from examples import screen_fno2d_log_pressure_transform_core as core


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/fno2d_log_pressure_screen_20261202_r2"
METRICS = ("field_rmse_K", "sma_rmse_K", "htf_rmse_K")
STATUS = "prepared_fno2d_log_pressure_multiseed_training_role_screen"


def _read_json_value(path: Path) -> Any:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, (dict, list)):
        raise ValueError(f"expected a JSON object or array in {path}")
    return value


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


# The original one-seed wrapper installs this reader so training-history JSON
# arrays can be checked without changing the protocol-bound fit runner.
core._read_json = _read_json_value


def _sources() -> dict[str, str]:
    return {
        "coordinator": core.fno._sha256_file(Path(__file__).resolve()),
        "single_seed_runner": core.fno._sha256_file(Path(core.__file__).resolve()),
        "fno2d_model": core.fno._sha256_file(ROOT / "SciML/models/operators/fno2d.py"),
        "baseline_runner": core.fno._sha256_file(ROOT / "examples/fno2d_training_role_case_cv.py"),
        "cohort_operator_runner": core.fno._sha256_file(ROOT / "examples/operator_training_cohort_case_cv.py"),
    }


def _artifact_hashes(output: Path) -> dict[str, str]:
    files = sorted(
        path
        for path in output.rglob("*")
        if path.is_file() and (path.parent != output or path.name == "protocol.json")
    )
    return {path.relative_to(output).as_posix(): core.fno._sha256_file(path) for path in files}


def _protocol(output: Path, data: dict[str, Any], folds: list[dict[str, Any]], estimates: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_protocol = _read_object(core.BASELINE / "protocol.json")
    baseline_summary = _read_object(core.BASELINE / "summary.json")
    baseline_verification = _read_object(core.BASELINE / "verification.json")
    input_protocol = _read_object(core.INPUT_AUDIT / "protocol.json")
    input_verification = _read_object(core.INPUT_AUDIT / "verification.json")
    return {
        "status": STATUS,
        "purpose": (
            "Three-seed paired sensitivity follow-up of the natural-log pressure transform after a one-seed, "
            "post-hoc screen. It reuses the same 37 training-role conditions and six folds, is not independent "
            "validation, and cannot promote the model or transform."
        ),
        "data_contract": {
            "dataset_source_content_sha256": data["dataset_source_content_sha256"],
            "dataset_file_sha256": data["dataset_file_sha256"],
            "split_protocol_sha256": data["split_protocol_sha256"],
            "training_role_case_count": data["training_case_count"],
            "training_field_record_count": data["training_field_count"],
            "calibration_and_test_fields_read": False,
            "fresh_solver_calls": 0,
        },
        "design": {
            "fold_assignment": core._fold_view(folds),
            "seeds": list(core.fno.SEEDS),
            "fit_count": len(folds) * len(core.fno.SEEDS),
            "updates_per_fit": core.fno.UPDATES,
            "total_updates": len(folds) * len(core.fno.SEEDS) * core.fno.UPDATES,
            "evaluation_role": "the frozen 37-condition training role only",
            "calibration_and_test_replayed": False,
            "training_validation_case_overlap": False,
            "promotion_permitted": False,
            "interpretation_boundary": (
                "All three seeds reuse the same post-hoc cohort and folds. Seed replication measures sensitivity "
                "to initialization on this cohort; it does not provide an independent validation set or establish "
                "parameter-group transfer."
            ),
        },
        "intervention": {
            "public_feature_label": "pressure_Pa",
            "transform": "natural logarithm of pressure divided by 1 MPa before fold-local standardization",
            "other_features_changed": False,
        },
        "model_and_training": {
            "family": "the verified 93,762-parameter space-time FNO2D",
            "configuration": core.fno.asdict(core.fno.CONFIG),
            "optimizer": "AdamW",
            "learning_rate": core.fno.LEARNING_RATE,
            "weight_decay": core.fno.WEIGHT_DECAY,
            "gradient_clip_norm": core.fno.GRADIENT_CLIP,
            "dtype": "CPU float64",
            "estimated_training_minutes_by_seed": estimates,
            "estimated_total_training_minutes": sum(float(row["estimated_training_minutes"]) for row in estimates),
        },
        "references": {
            "raw_pressure_baseline": {
                "path": core.BASELINE.relative_to(ROOT).as_posix(),
                "protocol_sha256": core.fno._sha256_file(core.BASELINE / "protocol.json"),
                "summary_sha256": core.fno._sha256_file(core.BASELINE / "summary.json"),
                "verification_sha256": core.fno._sha256_file(core.BASELINE / "verification.json"),
                "verification_status": baseline_verification.get("status"),
                "verified_fit_count": baseline_verification.get("verified_checkpoints"),
                "training_case_count": baseline_protocol.get("data_contract", {}).get("training_case_count"),
                "summary_status": baseline_summary.get("status"),
            },
            "one_seed_log_pressure_screen": {
                "path": "evidence/local_studies/fno2d_log_pressure_screen_20261202_r1",
                "protocol_sha256": core.fno._sha256_file(core.DEFAULT_OUTPUT / "protocol.json"),
                "verification_sha256": core.fno._sha256_file(core.DEFAULT_OUTPUT / "verification.json"),
                "verification_status": _read_object(core.DEFAULT_OUTPUT / "verification.json").get("status"),
            },
            "static_input_range_audit": {
                "path": core.INPUT_AUDIT.relative_to(ROOT).as_posix(),
                "protocol_sha256": core.fno._sha256_file(core.INPUT_AUDIT / "protocol.json"),
                "verification_sha256": core.fno._sha256_file(core.INPUT_AUDIT / "verification.json"),
                "verification_status": input_verification.get("status"),
                "protocol_status": input_protocol.get("status"),
            },
        },
        "source_sha256": _sources(),
        "output_path": output.relative_to(ROOT).as_posix(),
    }


def _preflight(output: Path) -> dict[str, Any]:
    output = output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("experiment output must remain inside the repository workspace") from error
    if output.exists():
        raise FileExistsError(f"preserve previous evidence; choose a new output directory: {output}")

    data = core._load_training_only()
    folds = core._folds(data)
    if len(folds) != 6 or len(core.fno.SEEDS) != 3 or core.fno.UPDATES != 150:
        raise ValueError("the approved design requires six folds, three seeds, and 150 updates per fit")
    if data["training_case_count"] != 37 or data["calibration_test_fields_read"] or data["solver_calls"] != 0:
        raise ValueError("training-only dataset contract failed")

    estimates: list[dict[str, Any]] = []
    for seed in core.fno.SEEDS:
        core.SEED = int(seed)
        subrun = output / f"seed_{seed}"
        core._preflight(subrun)
        references = core._references(data, folds)
        seconds = sum(float(references["baseline_metrics"][fold["fold"]]["training_seconds"]) for fold in folds)
        estimates.append({"seed": int(seed), "estimated_training_minutes": seconds / 60.0})
    core.SEED = int(core.fno.SEEDS[0])

    protocol = _protocol(output, data, folds, estimates)
    return {
        "status": "passed_fno2d_log_pressure_multiseed_preflight",
        "output": output.relative_to(ROOT).as_posix(),
        "fit_count": protocol["design"]["fit_count"],
        "updates_per_fit": protocol["design"]["updates_per_fit"],
        "total_updates": protocol["design"]["total_updates"],
        "estimated_training_minutes": protocol["model_and_training"]["estimated_total_training_minutes"],
        "training_role_case_count": data["training_case_count"],
        "folds_and_seeds": {"fold_count": len(folds), "seeds": list(core.fno.SEEDS)},
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "promotion_permitted": False,
        "protocol": protocol,
    }


def _aggregate(output: Path, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    if len(summaries) != len(core.fno.SEEDS):
        raise ValueError("the aggregate requires exactly three seed summaries")
    seeds = [int(row["seed"]) for row in summaries]
    if seeds != [int(seed) for seed in core.fno.SEEDS]:
        raise ValueError("seed summaries are missing or out of protocol order")

    paired: dict[str, Any] = {}
    for metric in METRICS:
        raw = [float(row["raw_pressure_matched_seed_oof"][metric]) for row in summaries]
        transformed = [float(row["transformed_log_pressure_oof"][metric]) for row in summaries]
        delta = [float(row["paired_seed_delta"][metric]["transformed_minus_raw_K"]) for row in summaries]
        relative = [float(row["paired_seed_delta"][metric]["relative_change_percent"]) for row in summaries]
        paired[metric] = {
            "raw_pressure_mean_across_seeds_K": statistics.mean(raw),
            "transformed_pressure_mean_across_seeds_K": statistics.mean(transformed),
            "mean_paired_delta_K": statistics.mean(delta),
            "sample_sd_paired_delta_K": statistics.stdev(delta),
            "mean_paired_relative_change_percent": statistics.mean(relative),
            "sample_sd_paired_relative_change_percent": statistics.stdev(relative),
            "per_seed": [
                {"seed": seed, "raw_pressure_K": before, "transformed_pressure_K": after,
                 "paired_delta_K": change, "paired_relative_change_percent": pct}
                for seed, before, after, change, pct in zip(seeds, raw, transformed, delta, relative, strict=True)
            ],
        }

    by_group: dict[str, Any] = {}
    for group in ("1", "2"):
        by_group[group] = {}
        for metric in METRICS:
            rows = [summary["paired_seed_delta_by_parameter_group"][group][metric] for summary in summaries]
            deltas = [float(row["transformed_minus_raw_K"]) for row in rows]
            relative = [float(row["relative_change_percent"]) for row in rows]
            by_group[group][metric] = {
                "mean_paired_delta_K": statistics.mean(deltas),
                "sample_sd_paired_delta_K": statistics.stdev(deltas),
                "mean_paired_relative_change_percent": statistics.mean(relative),
                "sample_sd_paired_relative_change_percent": statistics.stdev(relative),
            }

    cases_by_hash: dict[str, list[dict[str, Any]]] = {}
    for summary in summaries:
        for row in summary["paired_seed_parameter_2_case_deltas"]:
            cases_by_hash.setdefault(str(row["case_sha256"]), []).append(row)
    case_deltas = []
    for case_hash, rows in sorted(cases_by_hash.items()):
        if len(rows) != len(seeds):
            raise ValueError(f"Parameter 2 case {case_hash} is missing a seed result")
        metrics = {}
        for metric in METRICS:
            values = [float(row["delta"][metric]["transformed_minus_raw_K"]) for row in rows]
            relative = [float(row["delta"][metric]["relative_change_percent"]) for row in rows]
            metrics[metric] = {
                "mean_paired_delta_K": statistics.mean(values),
                "sample_sd_paired_delta_K": statistics.stdev(values),
                "mean_paired_relative_change_percent": statistics.mean(relative),
                "sample_sd_paired_relative_change_percent": statistics.stdev(relative),
                # JSON object keys are strings.  Keep the in-memory aggregate
                # canonical in the same representation as the persisted
                # summary so verify-only replay is stable across a write/read
                # round trip.
                "per_seed_delta_K": dict(zip((str(seed) for seed in seeds), values, strict=True)),
            }
        case_deltas.append({"case_sha256": case_hash, "seed_count": len(rows), "metrics": metrics})

    return {
        "status": "completed_fno2d_log_pressure_multiseed_training_role_screen",
        "output_path": output.relative_to(ROOT).as_posix(),
        "dataset_source_content_sha256": summaries[0]["dataset_source_content_sha256"],
        "training_case_count": summaries[0]["training_case_count"],
        "training_field_record_count": summaries[0]["training_field_record_count"],
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "fold_count": 6,
        "seeds": seeds,
        "fit_count": 18,
        "updates_per_fit": core.fno.UPDATES,
        "total_updates": 18 * core.fno.UPDATES,
        "paired_oof_delta_across_seeds": paired,
        "paired_oof_delta_by_parameter_group": by_group,
        "parameter_2_case_paired_deltas": case_deltas,
        "per_seed_summary_paths": [f"seed_{seed}/summary.json" for seed in seeds],
        "promotion_decision": "No promotion; post-hoc same-cohort sensitivity screen only.",
    }


def _verify_existing(output: Path, *, persist: bool) -> dict[str, Any]:
    output = output.resolve()
    protocol = _read_object(output / "protocol.json")
    summary = _read_object(output / "summary.json")
    if protocol.get("status") != STATUS:
        raise ValueError("unexpected multiseed protocol status")
    if protocol.get("source_sha256") != _sources():
        raise ValueError("a source file changed after the multiseed protocol was frozen")
    data = core._load_training_only()
    folds = core._folds(data)
    if protocol.get("data_contract", {}).get("dataset_source_content_sha256") != data["dataset_source_content_sha256"]:
        raise ValueError("training-role dataset changed after the protocol was frozen")
    if protocol.get("design", {}).get("fold_assignment") != core._fold_view(folds):
        raise ValueError("fold assignment changed after the protocol was frozen")
    if summary.get("dataset_source_content_sha256") != data["dataset_source_content_sha256"]:
        raise ValueError("the summary refers to a different training-role dataset")

    seed_summaries = []
    seed_verifications = []
    for seed in core.fno.SEEDS:
        core.SEED = int(seed)
        seed_output = output / f"seed_{seed}"
        seed_verification = core._verify_existing(seed_output, persist=False)
        seed_summary = _read_object(seed_output / "summary.json")
        if seed_verification.get("verified_checkpoints") != len(folds):
            raise ValueError(f"seed {seed} has an incomplete checkpoint replay audit")
        if seed_summary.get("seed") != int(seed) or seed_summary.get("fit_count") != len(folds):
            raise ValueError(f"seed {seed} summary does not match the approved design")
        seed_summaries.append(seed_summary)
        seed_verifications.append(seed_verification)
    core.SEED = int(core.fno.SEEDS[0])

    recomputed = _aggregate(output, seed_summaries)
    actual = {key: value for key, value in summary.items() if key not in {"preflight", "training_wall_seconds", "artifact_sha256"}}
    if recomputed != actual:
        raise ValueError("multiseed summary does not recompute from verified seed outputs")
    wall = float(summary.get("training_wall_seconds", float("nan")))
    if not math.isfinite(wall) or wall <= 0:
        raise ValueError("recorded training wall time must be finite and positive")
    artifact_hashes = _artifact_hashes(output)
    if artifact_hashes != summary.get("artifact_sha256"):
        raise ValueError("multiseed artifact hashes do not match")
    if protocol.get("data_contract", {}).get("calibration_and_test_fields_read") is not False:
        raise ValueError("protocol does not preserve the calibration/test holdout")

    verification = {
        "status": "verified_fno2d_log_pressure_multiseed_training_role_screen",
        "protocol_sha256": core.fno._sha256_file(output / "protocol.json"),
        "dataset_source_content_sha256": data["dataset_source_content_sha256"],
        "verified_fit_count": len(seed_verifications) * len(folds),
        "verified_seed_count": len(seed_verifications),
        "maximum_checkpoint_replay_difference": max(
            float(row["maximum_replay_difference"]) for row in seed_verifications
        ),
        "exact_entry_gate_max_error_K": 0.0,
        "pooled_seed_scores_recomputed": True,
        "artifact_hashes_match": True,
        "calibration_and_test_fields_read": False,
        "fresh_solver_calls": 0,
        "fresh_training_calls": 0,
        "promotion_permitted": False,
        "same_cohort_posthoc_screen": True,
    }
    if persist:
        core.fno._write_json(output / "verification.json", verification)
    return verification


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    preflight = _preflight(output)
    output.mkdir(parents=True, exist_ok=False)
    core.fno._write_json(output / "protocol.json", preflight["protocol"])
    started = time.perf_counter()
    for seed in core.fno.SEEDS:
        core.SEED = int(seed)
        core.run(output / f"seed_{seed}")
    core.SEED = int(core.fno.SEEDS[0])
    seed_summaries = [_read_object(output / f"seed_{seed}" / "summary.json") for seed in core.fno.SEEDS]
    summary = _aggregate(output, seed_summaries)
    summary["preflight"] = {key: value for key, value in preflight.items() if key != "protocol"}
    summary["training_wall_seconds"] = time.perf_counter() - started
    summary["artifact_sha256"] = _artifact_hashes(output)
    core.fno._write_json(output / "summary.json", summary)
    verification = _verify_existing(output, persist=True)
    return {"summary": summary, "verification": verification}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.preflight and args.verify_only:
        parser.error("--preflight and --verify-only cannot be combined")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.preflight:
            result = _preflight(args.output)
            result.pop("protocol", None)
        elif args.verify_only:
            result = _verify_existing(args.output, persist=False)
        else:
            completed = run(args.output)
            result = {
                "status": completed["verification"]["status"],
                "output": str(args.output.resolve()),
                "training_wall_minutes": completed["summary"]["training_wall_seconds"] / 60.0,
                "paired_delta": completed["summary"]["paired_oof_delta_across_seeds"],
                "verified_fits": completed["verification"]["verified_fit_count"],
                "fresh_solver_calls": completed["verification"]["fresh_solver_calls"],
                "calibration_and_test_fields_read": completed["verification"]["calibration_and_test_fields_read"],
            }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

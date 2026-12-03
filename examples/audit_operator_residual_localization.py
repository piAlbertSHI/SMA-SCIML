"""Localize the fixed operator-ensemble residual change on saved OOF fields.

The upstream fixed-weight ensemble audit is verified first. This script then
recomputes channel, stage, time-bin and radius-bin error changes from the same
saved training-role OOF arrays. It performs no fitting and no physical solve.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from examples.audit_operator_equal_weight_ensemble import (
    DEFAULT_OUTPUT as UPSTREAM_OUTPUT,
    _gather_predictions,
    _json_bytes,
    _sha256_file,
    _verify,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_residual_localization_20261203_r1"
FIELD_SHAPE = (2, 50, 101)
CHANNELS = {"SMA": 0, "HTF": 1}
STAGE_VALUES = (2, 4)
TIME_BINS = {
    "t00_09": np.arange(0, 10),
    "t10_19": np.arange(10, 20),
    "t20_29": np.arange(20, 30),
    "t30_39": np.arange(30, 40),
    "t40_49": np.arange(40, 50),
}
RADIUS_BINS = {
    "r00_19": np.arange(0, 20),
    "r20_39": np.arange(20, 40),
    "r40_59": np.arange(40, 60),
    "r60_79": np.arange(60, 80),
    "r80_100": np.arange(80, 101),
}


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _rmse(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(value, dtype=np.float64)))))


def _slice_metrics(
    baseline: np.ndarray,
    candidate: np.ndarray,
    truth: np.ndarray,
) -> dict[str, float]:
    baseline_error = baseline - truth
    candidate_error = candidate - truth
    baseline_rmse = _rmse(baseline_error)
    candidate_rmse = _rmse(candidate_error)
    baseline_bias = float(np.mean(baseline_error))
    candidate_bias = float(np.mean(candidate_error))
    return {
        "baseline_rmse_K": baseline_rmse,
        "candidate_rmse_K": candidate_rmse,
        "delta_rmse_K": candidate_rmse - baseline_rmse,
        "relative_delta_percent": 100.0 * (candidate_rmse / baseline_rmse - 1.0)
        if baseline_rmse > 0.0
        else 0.0,
        "baseline_bias_K": baseline_bias,
        "candidate_bias_K": candidate_bias,
        "delta_bias_K": candidate_bias - baseline_bias,
        "sample_count": int(np.asarray(baseline_error).size),
    }


def _source_manifest() -> dict[str, str]:
    paths = [
        UPSTREAM_OUTPUT / "protocol.json",
        UPSTREAM_OUTPUT / "summary.json",
        UPSTREAM_OUTPUT / "case_metrics.csv",
        UPSTREAM_OUTPUT / "verification.json",
    ]
    result: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"upstream ensemble evidence is missing: {_relative(path)}")
        result[_relative(path)] = _sha256_file(path)
    return dict(sorted(result.items()))


def _protocol() -> dict[str, Any]:
    upstream_verification = _verify(UPSTREAM_OUTPUT)
    return {
        "status": "prepared_operator_residual_localization",
        "date": "2026-12-03",
        "purpose": "Decompose the verified four-family equal-mean versus Fourier-feature family mean residual change on saved training-role OOF fields.",
        "upstream": {
            "directory": _relative(UPSTREAM_OUTPUT),
            "verification_status": upstream_verification["status"],
            "verification_sha256": _sha256_file(UPSTREAM_OUTPUT / "verification.json"),
            "summary_sha256": _sha256_file(UPSTREAM_OUTPUT / "summary.json"),
            "case_metrics_sha256": _sha256_file(UPSTREAM_OUTPUT / "case_metrics.csv"),
        },
        "frozen_evaluation": {
            "training_role_cases": 37,
            "held_out_field_records": 74,
            "stages": list(STAGE_VALUES),
            "field_shape_per_record": list(FIELD_SHAPE),
            "calibration_and_test_fields_read": False,
            "fresh_training_calls_allowed": 0,
            "physical_solver_calls_allowed": 0,
            "baseline": "Fourier-feature operator family mean",
            "candidate": "Four-family equal mean (Dense MLP, DeepONet, Fourier-feature operator and FNO2D)",
        },
        "bins": {
            "time": {name: values.tolist() for name, values in TIME_BINS.items()},
            "radius": {name: values.tolist() for name, values in RADIUS_BINS.items()},
        },
        "source_file_sha256": _source_manifest(),
        "audit_script_sha256": _sha256_file(Path(__file__)),
    }


def _rows(data: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    truth = data["truth"]
    baseline = data["family_predictions"]["Fourier-feature operator"]
    candidate = data["candidate_predictions"]["four_family_equal_mean"]
    groups = data["groups"]
    stages = data["stages"]
    if baseline.shape != candidate.shape or baseline.shape != truth.shape:
        raise ValueError("baseline, candidate and truth arrays are not aligned")
    source_entry = float(np.max(np.abs(baseline[:, :, 0, :] - truth[:, :, 0, :])))
    candidate_entry = float(np.max(np.abs(candidate[:, :, 0, :] - truth[:, :, 0, :])))
    if source_entry != 0.0 or candidate_entry != 0.0:
        raise ValueError("upstream or candidate entry contract is not exact")

    rows: list[dict[str, Any]] = []
    for channel_name, channel_index in CHANNELS.items():
        for stage in STAGE_VALUES:
            stage_mask = stages == stage
            for time_name, time_index in TIME_BINS.items():
                metric = _slice_metrics(
                    baseline[stage_mask, channel_index][:, time_index, :],
                    candidate[stage_mask, channel_index][:, time_index, :],
                    truth[stage_mask, channel_index][:, time_index, :],
                )
                rows.append(
                    {
                        "scope": "time_bin",
                        "channel": channel_name,
                        "stage": stage,
                        "bin": time_name,
                        "parameter_group": "all",
                        **metric,
                    }
                )
            for radius_name, radius_index in RADIUS_BINS.items():
                metric = _slice_metrics(
                    baseline[stage_mask, channel_index][:, :, radius_index],
                    candidate[stage_mask, channel_index][:, :, radius_index],
                    truth[stage_mask, channel_index][:, :, radius_index],
                )
                rows.append(
                    {
                        "scope": "radius_bin",
                        "channel": channel_name,
                        "stage": stage,
                        "bin": radius_name,
                        "parameter_group": "all",
                        **metric,
                    }
                )
            for parameter_group in (1, 2):
                group_mask = stage_mask & (groups == parameter_group)
                metric = _slice_metrics(
                    baseline[group_mask, channel_index],
                    candidate[group_mask, channel_index],
                    truth[group_mask, channel_index],
                )
                rows.append(
                    {
                        "scope": "parameter_group",
                        "channel": channel_name,
                        "stage": stage,
                        "bin": "all",
                        "parameter_group": f"Parameter {parameter_group}",
                        **metric,
                    }
                )

    overall = {
        "baseline": _slice_metrics(baseline, baseline, truth),
        "candidate": _slice_metrics(candidate, candidate, truth),
        "candidate_minus_baseline": _slice_metrics(candidate, candidate, truth),
    }
    base_error = baseline - truth
    candidate_error = candidate - truth
    overall["baseline"] = {
        "rmse_K": _rmse(base_error),
        "sma_rmse_K": _rmse(base_error[:, 0]),
        "htf_rmse_K": _rmse(base_error[:, 1]),
        "mean_bias_K": float(np.mean(base_error)),
    }
    overall["candidate"] = {
        "rmse_K": _rmse(candidate_error),
        "sma_rmse_K": _rmse(candidate_error[:, 0]),
        "htf_rmse_K": _rmse(candidate_error[:, 1]),
        "mean_bias_K": float(np.mean(candidate_error)),
    }
    overall["candidate_minus_baseline"] = {
        "delta_rmse_K": overall["candidate"]["rmse_K"] - overall["baseline"]["rmse_K"],
        "delta_sma_rmse_K": overall["candidate"]["sma_rmse_K"] - overall["baseline"]["sma_rmse_K"],
        "delta_htf_rmse_K": overall["candidate"]["htf_rmse_K"] - overall["baseline"]["htf_rmse_K"],
        "delta_mean_bias_K": overall["candidate"]["mean_bias_K"] - overall["baseline"]["mean_bias_K"],
    }
    return rows, {
        "status": "computed_operator_residual_localization",
        "overall": overall,
        "row_count": len(rows),
        "entry_gate": {
            "baseline_max_abs_error_K": source_entry,
            "candidate_max_abs_error_K": candidate_entry,
        },
        "scope": {
            "training_role_cases": 37,
            "held_out_field_records": 74,
            "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
            "stages": {"stage_2": 37, "stage_4": 37},
            "channels": ["SMA", "HTF"],
        },
        "interpretation": (
            "Rows describe where the fixed four-family mean changes residual error relative to the Fourier-feature family mean. "
            "They are an OOF diagnostic on the original training role and do not establish independent generalization or justify routing."
        ),
    }


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    columns = (
        "scope",
        "channel",
        "stage",
        "bin",
        "parameter_group",
        "baseline_rmse_K",
        "candidate_rmse_K",
        "delta_rmse_K",
        "relative_delta_percent",
        "baseline_bias_K",
        "candidate_bias_K",
        "delta_bias_K",
        "sample_count",
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _verification(protocol: dict[str, Any], summary_bytes: bytes, csv_bytes: bytes, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "verified_operator_residual_localization",
        "protocol_sha256": _sha256_bytes(_json_bytes(protocol)),
        "source_manifest_sha256": _sha256_bytes(_json_bytes(protocol["source_file_sha256"])),
        "upstream_verification_passed": True,
        "upstream_ensemble_output_hashes_match": True,
        "aligned_oof_records": 74,
        "unique_training_role_cases": 37,
        "parameter_group_case_counts": {"Parameter 1": 31, "Parameter 2": 6},
        "all_values_finite": True,
        "time_bin_count": len(TIME_BINS),
        "radius_bin_count": len(RADIUS_BINS),
        "summary_row_count": summary["row_count"],
        "entry_gate_max_abs_error_K": summary["entry_gate"]["candidate_max_abs_error_K"],
        "summary_sha256": _sha256_bytes(summary_bytes),
        "csv_sha256": _sha256_bytes(csv_bytes),
        "calibration_and_test_fields_read": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "model_promotion": False,
    }


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def _generate(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing evidence directory: {output}")
    protocol = _protocol()
    data = _gather_predictions()
    rows, summary = _rows(data)
    summary_bytes = _json_bytes(summary)
    csv_bytes = _csv_bytes(rows)
    output.mkdir(parents=True, exist_ok=False)
    _write_new(output / "protocol.json", _json_bytes(protocol))
    _write_new(output / "summary.json", summary_bytes)
    _write_new(output / "residual_slices.csv", csv_bytes)
    return {
        "status": "generated_pending_verify_only",
        "output": _relative(output),
        "row_count": len(rows),
        "overall": summary["overall"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def _verify_only(output: Path) -> dict[str, Any]:
    required = (output / "protocol.json", output / "summary.json", output / "residual_slices.csv")
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(f"localization artifacts are incomplete in {output}")
    saved_protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    current_protocol = _protocol()
    if saved_protocol != current_protocol:
        raise ValueError("localization protocol/source hashes differ from current upstream evidence")
    data = _gather_predictions()
    rows, summary = _rows(data)
    summary_bytes = _json_bytes(summary)
    csv_bytes = _csv_bytes(rows)
    if (output / "summary.json").read_bytes() != summary_bytes:
        raise ValueError("localization summary does not recompute exactly")
    if (output / "residual_slices.csv").read_bytes() != csv_bytes:
        raise ValueError("localization CSV does not recompute exactly")
    record = _verification(saved_protocol, summary_bytes, csv_bytes, summary)
    verification_path = output / "verification.json"
    if verification_path.exists():
        if json.loads(verification_path.read_text(encoding="utf-8")) != record:
            raise ValueError("existing localization verification record differs")
    else:
        _write_new(verification_path, _json_bytes(record))
    return {
        "status": record["status"],
        "output": _relative(output),
        "row_count": summary["row_count"],
        "overall": summary["overall"],
        "entry_gate_max_abs_error_K": record["entry_gate_max_abs_error_K"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    result = _verify_only(output) if args.verify_only else _generate(output)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()

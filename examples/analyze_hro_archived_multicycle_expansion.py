"""Localize archived HRO data-expansion errors from frozen predictions only.

This analysis performs no fitting or physical-solver calls. It reads the
reserved three-cycle truth only after the registered six-fit comparison and
its independent replay have completed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from examples.fit_hro_archived_multicycle_expansion import (
    COHORTS,
    FIELD_KEYS_3C,
    PARAMETERS,
    ROOT,
    SEEDS,
    _validate_archive,
    case_key,
)
from SciML.models.v12.multistep_historical import sha


DEFAULT_RUN = ROOT / "evidence/local_studies/hro_archived_multicycle_expansion_20261202_r2"
OUTPUT_NAME = "c3s4_localization.json"


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(prediction - truth))))


def _comparison(reference: list[float], expanded: list[float]) -> dict:
    reference_mean = float(np.mean(reference))
    expanded_mean = float(np.mean(expanded))
    return {
        "reference_seed_rmse": reference,
        "expanded_seed_rmse": expanded,
        "reference_mean_rmse": reference_mean,
        "expanded_mean_rmse": expanded_mean,
        "relative_change_percent": float((expanded_mean / reference_mean - 1.) * 100.) if reference_mean else 0.,
        "expanded_better_seeds": int(sum(new < old for old, new in zip(reference, expanded))),
        "seed_count": len(reference),
    }


def analyze(run: Path) -> dict:
    run = run.resolve()
    data, _ = _validate_archive()
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["status"] != "completed_archived_multicycle_hro_expansion_comparison":
        raise ValueError("The source comparison is not a completed valid run")
    if not summary.get("all_fits_completed_before_holdout_evaluation"):
        raise ValueError("The registered holdout-open gate did not pass")
    if not summary.get("paired_initialization", {}).get("verified"):
        raise ValueError("Paired model initialization was not verified")
    if summary["fresh_solver_calls"] != 0 or protocol["fresh_solver_calls"] != 0:
        raise ValueError("Unexpected physical-solver call")
    source_path = ROOT / protocol["data_provenance"]["derived_archive_path"]
    if sha(source_path) != protocol["data_provenance"]["derived_archive_sha256"]:
        raise ValueError("Archived source data hash differs from the training protocol")

    case_keys = [case_key(str(value)) for value in data["3cycle_case_ids"].tolist()]
    if case_keys != protocol["reserved_three_cycle_case_keys"]:
        raise ValueError("Reserved three-cycle case identity/order changed")
    labels = data["3cycle_parameter_labels"].tolist()
    if set(labels) != set(PARAMETERS) or any(labels.count(label) != 1 for label in PARAMETERS):
        raise ValueError("Expected one reserved case for each public Parameter group")

    prediction: dict[str, dict[int, np.ndarray]] = {cohort: {} for cohort in COHORTS}
    prediction_hashes = {}
    for cohort in COHORTS:
        for seed in SEEDS:
            rel = f"{cohort}/s{seed}/holdout_predictions.npz"
            prediction_path = run / rel
            expected = summary["artifacts"].get(rel)
            if not expected or sha(prediction_path) != expected:
                raise ValueError(f"Saved prediction hash is absent or invalid: {rel}")
            with np.load(prediction_path, allow_pickle=False) as saved:
                if saved["case_keys"].tolist() != case_keys:
                    raise ValueError(f"Saved prediction case keys changed: {rel}")
                prediction[cohort][seed] = saved["field_predictions"]
            prediction_hashes[rel] = expected

    field_index = FIELD_KEYS_3C.index((3, 4))
    times = np.arange(1, 50, dtype=float) / 49.
    radius = np.arange(101, dtype=float) / 100.
    time_masks = {
        "post_entry": (times > 0.) & (times <= .2),
        "middle": (times > .2) & (times <= .6),
        "late": (times > .6) & (times <= 1.),
    }
    radial_masks = {
        "inner": radius <= (1. / 3.),
        "middle": (radius > (1. / 3.)) & (radius <= (2. / 3.)),
        "outer": radius > (2. / 3.),
    }
    truth = data["3cycle_field_truth"][:, field_index, :, 1:, :]
    by_parameter = {}
    for case_index, label in enumerate(labels):
        by_parameter[label] = {"case_key": case_keys[case_index], "fields": {}}
        for channel, field_name in enumerate(("sma_K", "htf_K")):
            reference_values = {
                seed: prediction[COHORTS[0]][seed][case_index, field_index, channel, 1:, :]
                for seed in SEEDS
            }
            expanded_values = {
                seed: prediction[COHORTS[1]][seed][case_index, field_index, channel, 1:, :]
                for seed in SEEDS
            }

            def score_mask(time_mask: np.ndarray, radius_mask: np.ndarray) -> dict:
                reference = [_rmse(reference_values[seed][time_mask][:, radius_mask],
                                   truth[case_index, channel][time_mask][:, radius_mask]) for seed in SEEDS]
                expanded = [_rmse(expanded_values[seed][time_mask][:, radius_mask],
                                  truth[case_index, channel][time_mask][:, radius_mask]) for seed in SEEDS]
                return _comparison(reference, expanded)

            full_time = np.ones(49, dtype=bool)
            full_radius = np.ones(101, dtype=bool)
            by_parameter[label]["fields"][field_name] = {
                "all_future_points": score_mask(full_time, full_radius),
                "time_windows": {name: score_mask(mask, full_radius) for name, mask in time_masks.items()},
                "radial_bands": {name: score_mask(full_time, mask) for name, mask in radial_masks.items()},
            }

    pooled = {}
    for channel, field_name in enumerate(("sma_K", "htf_K")):
        reference, expanded = [], []
        for seed in SEEDS:
            reference.append(_rmse(
                prediction[COHORTS[0]][seed][:, field_index, channel, 1:, :], truth[:, channel]
            ))
            expanded.append(_rmse(
                prediction[COHORTS[1]][seed][:, field_index, channel, 1:, :], truth[:, channel]
            ))
        pooled[field_name] = _comparison(reference, expanded)

    return {
        "status": "completed_posthoc_c3s4_error_localization",
        "source_run": run.relative_to(ROOT).as_posix(),
        "source_summary_sha256": sha(summary_path),
        "source_archive_sha256": protocol["data_provenance"]["derived_archive_sha256"],
        "prediction_artifact_sha256": prediction_hashes,
        "protocol": {
            "cohorts": list(COHORTS),
            "seeds": list(SEEDS),
            "parameter_groups": list(PARAMETERS),
            "reserved_cases_per_parameter": 1,
            "field": "cycle 3, stage 4",
            "time_zero_excluded": True,
            "time_windows": {name: [float(times[mask][0]), float(times[mask][-1])]
                             for name, mask in time_masks.items()},
            "radial_bands": {"inner": "r_norm <= 1/3", "middle": "1/3 < r_norm <= 2/3",
                             "outer": "r_norm > 2/3"},
            "rmse_grid_weighting": "uniform over sampled time and radius nodes; no area weighting",
            "new_training_fits": 0,
            "fresh_solver_calls": 0,
            "official_or_new_test_cases": 0,
        },
        "pooled_two_case": pooled,
        "by_parameter": by_parameter,
        "limitations": [
            "Only one reserved case is available in each Parameter group; regional patterns are descriptive, not population estimates.",
            "Uniform node RMSE is not area-weighted and the radial/time bins are post-hoc diagnostics.",
            "The archived pipeline fingerprint differs from the current HRO corpus and raw MAT artifacts were unavailable for re-hashing.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.run = args.run.resolve()
    output = args.run / OUTPUT_NAME
    result = analyze(args.run)
    if args.verify_only:
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved != result:
            raise ValueError("Recomputed case/time/radial RMSE differs from the saved localization")
        response = {
            "status": "verified_posthoc_c3s4_error_localization",
            "parameter_groups": list(PARAMETERS),
            "cases": len(result["by_parameter"]),
            "seeds": len(SEEDS),
            "training_fits": 0,
            "solver_calls": 0,
            "comparison": "exact JSON equality",
        }
    else:
        if output.exists():
            raise FileExistsError(f"Preserve existing analysis; refusing to overwrite {output}")
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")
        response = {"status": result["status"], "output": output.relative_to(ROOT).as_posix(),
                    "training_fits": 0, "solver_calls": 0}
    print(json.dumps(response, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

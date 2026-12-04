"""Localize late Stage-4 HTF residual errors by parameter group and radius.

This is a verify-only analysis over predictions already saved by the compact
FNO2D, late-HTF-weighted FNO2D and fold-local learned-gate studies. It does
not train a model, read official test labels or call the physical solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
COMPACT = ROOT / "evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2"
WEIGHTED = ROOT / "evidence/local_studies/pod_ridge_late_htf_weighted_fno_20261201_r1"
LEARNED = ROOT / "evidence/local_studies/pod_ridge_learned_stage4_late_htf_gate_20261201_r2"
SEEDS = (20261121, 20261122, 20261123)
TIME_INDICES = np.arange(30, 50)
RADIAL_BINS = (("inner", 0, 24), ("middle", 25, 74), ("outer", 75, 100))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_rows() -> list[tuple[int, int, dict[str, np.ndarray], np.ndarray, np.ndarray]]:
    rows = []
    for fold in range(1, 5):
        for seed in SEEDS:
            compact_path = COMPACT / "corrections" / "FNO2D" / f"fold_{fold:02d}" / f"seed_{seed}" / "validation_predictions.npz"
            weighted_path = WEIGHTED / "corrections" / "FNO2D" / f"fold_{fold:02d}" / f"seed_{seed}" / "validation_predictions.npz"
            learned_path = LEARNED / "corrections" / "FNO2D" / f"fold_{fold:02d}" / f"seed_{seed}" / "validation_predictions.npz"
            with np.load(compact_path, allow_pickle=False) as saved:
                compact = {key: saved[key].copy() for key in saved.files}
            with np.load(weighted_path, allow_pickle=False) as saved:
                weighted = saved["prediction"].copy()
                if not np.array_equal(saved["truth"], compact["truth"]):
                    raise ValueError(f"truth mismatch in weighted study: fold={fold}, seed={seed}")
            with np.load(learned_path, allow_pickle=False) as saved:
                learned = saved["prediction"].copy()
                if not np.array_equal(saved["truth"], compact["truth"]):
                    raise ValueError(f"truth mismatch in learned-gate study: fold={fold}, seed={seed}")
            rows.append((fold, seed, compact, weighted, learned))
    return rows


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _record(
    rows: list[tuple[int, int, dict[str, np.ndarray], np.ndarray, np.ndarray]],
    *,
    group: int,
    cycle: int,
    model: str,
    radial_name: str,
    radial_start: int,
    radial_end: int,
) -> dict[str, Any]:
    prediction_errors: list[np.ndarray] = []
    baseline_errors: list[np.ndarray] = []
    corrections: list[np.ndarray] = []
    for _, _, data, weighted, learned in rows:
        mask = (data["stage"] == 4) & (data["cycle"] == cycle) & (data["parameter_group"] == group)
        if not mask.any():
            continue
        prediction = {"compact": data["prediction"], "weighted": weighted, "learned": learned}[model]
        truth = data["truth"][mask, 1][:, TIME_INDICES, radial_start : radial_end + 1]
        baseline = data["pod_prediction"][mask, 1][:, TIME_INDICES, radial_start : radial_end + 1]
        candidate = prediction[mask, 1][:, TIME_INDICES, radial_start : radial_end + 1]
        prediction_errors.append((candidate - truth).reshape(-1))
        baseline_errors.append((baseline - truth).reshape(-1))
        corrections.append((candidate - baseline).reshape(-1))

    if not prediction_errors:
        raise ValueError(f"no records for Parameter {group}, cycle {cycle}")
    prediction_error = np.concatenate(prediction_errors)
    baseline_error = np.concatenate(baseline_errors)
    correction = np.concatenate(corrections)
    correction_norm = float(np.sum(correction * correction))
    alpha = float(np.sum((-baseline_error) * correction) / correction_norm) if correction_norm else None
    return {
        "parameter_group": f"Parameter {group}",
        "cycle": cycle,
        "stage": 4,
        "time_window": "0.6-1.0",
        "radial_bin": radial_name,
        "model": model,
        "prediction_rmse_K": _rmse(prediction_error),
        "pod_ridge_rmse_K": _rmse(baseline_error),
        "correction_rmse_K": _rmse(correction),
        "residual_alignment_alpha": alpha,
        "mean_correction_K": float(np.mean(correction)),
    }


def build_summary() -> dict[str, Any]:
    rows = _load_rows()
    records = []
    for group in (1, 2):
        for cycle in (1, 2):
            for model in ("compact", "weighted", "learned"):
                for radial_name, radial_start, radial_end in RADIAL_BINS:
                    records.append(
                        _record(
                            rows,
                            group=group,
                            cycle=cycle,
                            model=model,
                            radial_name=radial_name,
                            radial_start=radial_start,
                            radial_end=radial_end,
                        )
                    )
    return {
        "status": "completed_pod_ridge_late_htf_radial_diagnostic",
        "source_studies": [
            "pod_ridge_compact_fno_residual_20261201_r2",
            "pod_ridge_late_htf_weighted_fno_20261201_r1",
            "pod_ridge_learned_stage4_late_htf_gate_20261201_r2",
        ],
        "training_calls": 0,
        "solver_calls": 0,
        "official_test_labels_loaded": False,
        "rows": records,
        "contract": {
            "time_indices": [int(TIME_INDICES[0]), int(TIME_INDICES[-1])],
            "stage": 4,
            "channel": "HTF temperature",
            "radial_bins": {name: [start, end] for name, start, end in RADIAL_BINS},
            "parameter_labels": ["Parameter 1", "Parameter 2"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("output must remain inside the repository") from error
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.mkdir(parents=True)
    summary = build_summary()
    (output / "protocol.json").write_text(
        json.dumps(
            {
                "status": "prepared_pod_ridge_late_htf_radial_diagnostic",
                "purpose": "Localize late Stage-4 HTF residual errors by report-facing parameter group and radial band.",
                "data_contract": {
                    "training_calls": 0,
                    "physical_solver_calls": 0,
                    "official_test_labels_loaded": False,
                },
                "source_paths": [
                    str(COMPACT.relative_to(ROOT).as_posix()),
                    str(WEIGHTED.relative_to(ROOT).as_posix()),
                    str(LEARNED.relative_to(ROOT).as_posix()),
                ],
                "evaluation": summary["contract"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    verification = {
        "status": "verified_pod_ridge_late_htf_radial_diagnostic",
        "summary_sha256": _sha256(summary_path),
        "protocol_sha256": _sha256(output / "protocol.json"),
        "training_calls": 0,
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
        "records_recomputed": len(summary["rows"]),
    }
    (output / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()

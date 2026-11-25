"""Audit held-tail stability of the archived reduced local thermal fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOURCE = ROOT / "evidence/archive/wp5-local-thermal-r2"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp5_local_thermal_tail_20261126"


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new WP5 local-thermal tail audit directory")
    summary_path = source / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed_reduced_model_diagnostic":
        raise ValueError("unexpected local-thermal archive status")
    result_rows = []
    for row in summary["results"]:
        detail = json.loads((source / f"{row['tag']}.json").read_text(encoding="utf-8"))
        result_rows.append({
            "tag": row["tag"],
            "case_id": detail["case_id"],
            "stage": detail["stage"],
            "effective_rate_per_s": detail["effective_rate_per_s"],
            "classical_rate_per_s": detail["classical_rate_per_s"],
            "rate_relative_difference": detail["neural_vs_classical_rate_relative_difference"],
            "full_curve_rmse_K": detail["full_curve_rmse_K"],
            "held_tail_rmse_K": detail["held_tail_rmse_K"],
            "classical_held_tail_rmse_K": detail["classical_held_tail_rmse_K"],
            "neural_tail_better": detail["held_tail_rmse_K"] < detail["classical_held_tail_rmse_K"],
        })
    tail = np.asarray([row["held_tail_rmse_K"] for row in result_rows], dtype=float)
    classical = np.asarray([row["classical_held_tail_rmse_K"] for row in result_rows], dtype=float)
    rate_delta = np.asarray([row["rate_relative_difference"] for row in result_rows], dtype=float)
    report = {
        "status": "completed_wp5_local_thermal_tail_audit",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_summary_sha256": sha(summary_path),
        "record_count": len(result_rows),
        "records": result_rows,
        "tail_summary": {
            "neural_mean_rmse_K": float(tail.mean()),
            "classical_mean_rmse_K": float(classical.mean()),
            "neural_better_count": int((tail < classical).sum()),
            "classical_better_count": int((tail > classical).sum()),
            "equal_count": int((tail == classical).sum()),
            "max_neural_tail_rmse_K": float(tail.max()),
            "max_classical_tail_rmse_K": float(classical.max()),
            "mean_rate_relative_difference": float(rate_delta.mean()),
            "max_rate_relative_difference": float(rate_delta.max()),
        },
        "interpretation": "The reduced node model gives stable effective rates and mixed held-tail performance across six archived stages. It is a conditional reconstruction with observed HTF forcing, not SMA material-parameter identification or autonomous forecasting.",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "record_count": report["record_count"],
        "neural_better_count": report["tail_summary"]["neural_better_count"],
        "classical_better_count": report["tail_summary"]["classical_better_count"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

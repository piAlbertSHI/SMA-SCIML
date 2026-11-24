"""Reconcile existing-data field-operator branch metrics on one split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_branch_comparison_20261124"


def _read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new operator-branch comparison directory")
    fno = _read(ROOT / "evidence/local_studies/fno2d_confirmation_20261124/summary.json")
    pod = _read(ROOT / "evidence/local_studies/fno2d_pod_comparison_20261124/summary.json")
    graph = _read(ROOT / "evidence/experiments/graph_operator_confirmation_20261124/summary.json")
    rows = [
        {
            "model": "Persistence",
            "field_rmse_K": pod["pod_ridge"]["persistence_field_rmse_K"],
            "field_sd_K": 0.0,
            "sma_rmse_K": None,
            "htf_rmse_K": None,
            "updates_per_seed": 0,
            "selection_role": "reference",
        },
        {
            "model": "POD/Ridge rank-16",
            "field_rmse_K": pod["pod_ridge"]["field_rmse_K"],
            "field_sd_K": 0.0,
            "sma_rmse_K": pod["pod_ridge"]["sma_rmse_K"],
            "htf_rmse_K": pod["pod_ridge"]["htf_rmse_K"],
            "updates_per_seed": 0,
            "selection_role": "same-split lower-error reference",
        },
        {
            "model": "SpaceTimeFNO2d",
            "field_rmse_K": fno["aggregate"]["test_field_rmse_K"]["mean"],
            "field_sd_K": fno["aggregate"]["test_field_rmse_K"]["sd"],
            "sma_rmse_K": fno["aggregate"]["test_sma_rmse_K"]["mean"],
            "htf_rmse_K": fno["aggregate"]["test_htf_rmse_K"]["mean"],
            "updates_per_seed": fno["updates_per_seed"],
            "selection_role": "architecture branch",
        },
        {
            "model": "PathGraphSpaceTimeOperator",
            "field_rmse_K": graph["aggregate"]["test_field_rmse_K"]["mean"],
            "field_sd_K": graph["aggregate"]["test_field_rmse_K"]["sd"],
            "sma_rmse_K": graph["aggregate"]["test_sma_rmse_K"]["mean"],
            "htf_rmse_K": graph["aggregate"]["test_htf_rmse_K"]["mean"],
            "updates_per_seed": graph["updates_per_seed"],
            "selection_role": "architecture branch",
        },
    ]
    report = {
        "status": "verified_existing_data_operator_branch_comparison",
        "training_field_count": pod["training_field_count"],
        "held_out_field_count": pod["held_out_field_count"],
        "entry_observation_contract": "all learned branches receive observed stage-entry fields",
        "rows": rows,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "selection": "POD/Ridge remains the lower-error same-split reference. Graph and FNO2D remain architecture branches without transfer or autonomous claims.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({"status": report["status"], "rows": report["rows"], "fresh_solver_calls": 0}, indent=2))


if __name__ == "__main__":
    main()

"""Attribute strict-gate failures for the matched HTF continuation screens."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .multicycle_multistep import ROOT, write


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_boundary_failure_attribution_20261128_r1"
SCREEN_PATHS = {
    "mid_matched": ROOT / "evidence/local_studies/hro_htf_mid_matched_20261128_r1/summary.json",
    "boundary_balanced": ROOT / "evidence/local_studies/hro_htf_boundary_balanced_20261128_r2/summary.json",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _audit_screen(path: Path) -> dict:
    summary = json.loads(path.read_text(encoding="utf-8"))
    aggregate = summary["aggregate"]
    control_name = next(name for name in aggregate if "control" in name)
    candidate_names = [name for name in aggregate if name != control_name]
    if len(candidate_names) != 1:
        raise ValueError(f"Expected one candidate in {path}")
    candidate_name = candidate_names[0]
    reference = aggregate[control_name]
    candidate = aggregate[candidate_name]
    # Material-window rows are already the comparison group. Keep the explicit
    # loops readable and retain seed ordering.
    entry_failures = []
    mid_failures = []
    early_failures = []
    future_failures = []
    for material in ("recA", "recAS"):
        reference_windows = reference["window_metrics"]["by_material"][material]
        candidate_windows = candidate["window_metrics"]["by_material"][material]
        for metric in ("entry_sma_K", "entry_htf_K"):
            for index, (r, c) in enumerate(zip(reference_windows[metric]["values"], candidate_windows[metric]["values"])):
                if c > r * (1.0 + 1e-12):
                    entry_failures.append({"material": material, "metric": metric, "seed_index": index, "reference": float(r), "candidate": float(c), "change_fraction": float(c / r - 1.0)})
        for metric in ("mid_htf_all_K", "mid_htf_outer_K"):
            for index, (r, c) in enumerate(zip(reference_windows[metric]["values"], candidate_windows[metric]["values"])):
                if c > r * (1.0 + 1e-12):
                    mid_failures.append({"material": material, "metric": metric, "seed_index": index, "reference": float(r), "candidate": float(c), "change_fraction": float(c / r - 1.0)})
        for metric in ("early_outer_htf_K",):
            for index, (r, c) in enumerate(zip(reference_windows[metric]["values"], candidate_windows[metric]["values"])):
                if c > r * (1.0 + 1e-12):
                    early_failures.append({"material": material, "metric": metric, "seed_index": index, "reference": float(r), "candidate": float(c), "change_fraction": float(c / r - 1.0)})
        for metric in ("combined_future_K",):
            for index, (r, c) in enumerate(zip(reference["per_material"][material][metric]["values"], candidate["per_material"][material][metric]["values"])):
                if c > r * (1.0 + 1e-12):
                    future_failures.append({"material": material, "metric": metric, "seed_index": index, "reference": float(r), "candidate": float(c), "change_fraction": float(c / r - 1.0)})
    all_mid_failures = []
    for metric in ("mid_htf_all_K", "mid_htf_outer_K"):
        for index, (r, c) in enumerate(zip(reference["window_metrics"]["all"][metric]["values"], candidate["window_metrics"]["all"][metric]["values"])):
            if c > r * (1.0 + 1e-12):
                all_mid_failures.append({"metric": metric, "seed_index": index, "reference": float(r), "candidate": float(c), "change_fraction": float(c / r - 1.0)})
    state_regressions = []
    for metric, values in candidate["state"].items():
        for index, (r, c) in enumerate(zip(reference["state"][metric]["values"], values["values"])):
            if c > r * (1.0 + 1e-12):
                state_regressions.append({"metric": metric, "seed_index": index, "reference": float(r), "candidate": float(c), "change_fraction": float(c / r - 1.0)})
    return {
        "summary_sha256": _sha(path),
        "status": summary["status"],
        "candidate": candidate_name,
        "selected_candidate": summary["gates"]["selected_candidate"],
        "gate_record": summary["gates"]["candidates"][candidate_name],
        "failure_attribution": {
            "entry_gate": entry_failures,
            "mid_htf_material_gate": mid_failures,
            "mid_htf_all_scope_gate": all_mid_failures,
            "early_outer_gate": early_failures,
            "material_future_field_gate": future_failures,
            "state_seed_regressions": state_regressions,
        },
        "fresh_training_calls": int(summary.get("fresh_training_calls", 0)),
        "fresh_solver_calls": int(summary.get("fresh_solver_calls", 0)),
        "historical_test_cases_opened": bool(summary.get("sealed_test_cases_opened", True)),
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new failure-attribution directory")
    screens = {name: _audit_screen(path) for name, path in SCREEN_PATHS.items()}
    if any(record["selected_candidate"] is not None for record in screens.values()):
        raise ValueError("Failure attribution expects no selected candidate")
    result = {
        "status": "completed_hro_htf_boundary_failure_attribution",
        "screens": screens,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "historical_test_cases_opened": False,
        "interpretation": (
            "The audit localizes strict-gate failures by material, seed and metric. "
            "It reads sealed internal summaries only and does not promote a checkpoint."
        ),
    }
    output.mkdir(parents=True)
    write(output / "audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, ensure_ascii=False))

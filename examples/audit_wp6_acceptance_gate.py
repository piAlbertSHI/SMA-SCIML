"""Apply the conservative WP6 acceptance gate to existing ensemble predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from SciML.evaluation.wp6_risk_gate import REQUIRED_EVIDENCE, assess_prediction


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp6_acceptance_gate_20261124"


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new WP6 acceptance-gate audit directory")
    with np.load(ROOT / "data/uq_predictions.npz", allow_pickle=False) as uq, np.load(ROOT / "data/scalar63.npz", allow_pickle=False) as scalar:
        case_ids = scalar["case_ids"].astype(str)
        split = scalar["split"].astype(str)
        members = uq["member_predictions"].astype(float)
        if not np.array_equal(case_ids, uq["case_ids"].astype(str)):
            raise ValueError("UQ and scalar snapshots use different case order")
        mean = members.mean(axis=0)
        std = members.std(axis=0, ddof=1)
        target_scale = scalar["y"][split == "train"].astype(float).std(axis=0)
        target_scale = np.maximum(target_scale, 1e-12)
    normalized_uncertainty = std / target_scale
    max_uncertainty = normalized_uncertainty.max(axis=1)
    calibration_mask = split == "calibration"
    test_mask = split == "test"
    if not np.any(calibration_mask) or not np.any(test_mask):
        raise ValueError("calibration and test partitions are required")
    uncertainty_limit = float(np.quantile(max_uncertainty[calibration_mask], 0.95))
    evidence = {name: False for name in REQUIRED_EVIDENCE}
    decisions = []
    for index in np.flatnonzero(test_mask):
        decision = assess_prediction(np.asarray([max_uncertainty[index]]), uncertainty_limit, evidence)
        decisions.append({
            "case_id": case_ids[index],
            "max_normalized_uncertainty": float(max_uncertainty[index]),
            "decision": decision,
        })
    verdict_counts = {}
    for row in decisions:
        verdict = row["decision"]["verdict"]
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
    report = {
        "status": "verified_wp6_conservative_acceptance_gate",
        "calibration_rule": "95th percentile of maximum normalized ensemble spread on the calibration partition",
        "calibration_case_count": int(calibration_mask.sum()),
        "test_case_count": int(test_mask.sum()),
        "uncertainty_limit": uncertainty_limit,
        "required_evidence": list(REQUIRED_EVIDENCE),
        "evidence_used": evidence,
        "verdict_counts": verdict_counts,
        "decisions": decisions,
        "all_test_cases_rejected": all(row["decision"]["verdict"] == "reject" for row in decisions),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "The gate rejects every test prediction because independent calibration, unseen-domain validation, new-design solver confirmation, the energy contract and engineering limits are not established. This is a safety acceptance audit, not a performance benchmark.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({
        "status": report["status"],
        "uncertainty_limit": report["uncertainty_limit"],
        "test_case_count": report["test_case_count"],
        "verdict_counts": report["verdict_counts"],
        "fresh_solver_calls": report["fresh_solver_calls"],
    }, indent=2))


if __name__ == "__main__":
    main()

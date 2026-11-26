"""Verify the current WP6 uncertainty and acceptance boundary matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp6_acceptance_matrix_20261126_r1"
SOURCES = {
    "conservative_acceptance": ROOT / "evidence/local_studies/wp6_acceptance_gate_20261124/audit.json",
    "ensemble_uncertainty": ROOT / "evidence/local_studies/hro_ensemble_uncertainty_20261125/summary.json",
    "valid_only_conformal": ROOT / "evidence/local_studies/wp6_valid_only_conformal_20261126/audit.json",
    "hro_conformal": ROOT / "evidence/local_studies/wp6_hro_conformal_20261126/audit.json",
}


def _load() -> dict[str, dict[str, object]]:
    return {name: json.loads(path.read_text(encoding="utf-8")) for name, path in SOURCES.items()}


def _evaluate(source: dict[str, dict[str, object]]) -> dict[str, object]:
    conservative = source["conservative_acceptance"]
    uncertainty = source["ensemble_uncertainty"]
    valid_only = source["valid_only_conformal"]
    hro_conformal = source["hro_conformal"]
    if conservative.get("status") != "verified_wp6_conservative_acceptance_gate":
        raise ValueError("Unexpected conservative WP6 status")
    if conservative.get("verdict_counts", {}).get("reject") != conservative.get("test_case_count"):
        raise ValueError("Conservative gate did not reject every test case")
    if any(conservative.get("evidence_used", {}).values()):
        raise ValueError("Conservative gate unexpectedly reports complete evidence")
    if uncertainty.get("status") != "completed_hro_ensemble_uncertainty_diagnostic":
        raise ValueError("Unexpected ensemble uncertainty status")
    uncertainty_summary = uncertainty["sealed_test"]["summary"]
    if uncertainty_summary["mean_state_2sigma_coverage"] >= 0.9:
        raise ValueError("State coverage unexpectedly reached nominal level")
    if uncertainty_summary["mean_field_2sigma_coverage"] >= 0.9:
        raise ValueError("Field coverage unexpectedly reached nominal level")
    if uncertainty.get("acceptance", {}).get("engineering_acceptance_allowed"):
        raise ValueError("Uncertainty diagnostic cannot authorize engineering acceptance")
    if valid_only.get("status") != "completed_wp6_valid_only_conformal_audit":
        raise ValueError("Unexpected valid-only conformal status")
    if hro_conformal.get("status") != "completed_wp6_hro_conformal_diagnostic":
        raise ValueError("Unexpected HRO conformal status")
    if hro_conformal.get("acceptance", {}).get("engineering_acceptance_allowed"):
        raise ValueError("HRO conformal cannot authorize engineering acceptance")
    hro_test = hro_conformal["sealed_test"]
    matrix = [
        {
            "evidence": "conservative_acceptance",
            "scope": "13 historical scalar test cases",
            "result": "all predictions rejected",
            "acceptance_allowed": False,
            "limitation": "independent calibration, unseen-domain truth, energy and engineering limits absent",
        },
        {
            "evidence": "ensemble_uncertainty",
            "scope": "2 internal and 4 historical HRO cases",
            "result": {
                "state_2sigma_coverage": uncertainty_summary["mean_state_2sigma_coverage"],
                "field_2sigma_coverage": uncertainty_summary["mean_field_2sigma_coverage"],
            },
            "acceptance_allowed": False,
            "limitation": "descriptive spread signal without independent calibration",
        },
        {
            "evidence": "valid_only_conformal",
            "scope": "13-case calibration and 12 valid historical test cases",
            "result": "historical valid-only coverage reported",
            "acceptance_allowed": False,
            "limitation": "calibration role has no invalid class and finite-sample rank is extreme",
        },
        {
            "evidence": "hro_conformal",
            "scope": "2 internal calibration cases and 4 sealed historical test cases",
            "result": {
                "nominal_coverage": hro_conformal["nominal_coverage"],
                "state_mean_coverage": hro_test["state_mean_coverage"],
                "field_mean_coverage": hro_test["field_mean_coverage"],
                "state_multiplier": hro_conformal["calibration"]["state_multiplier"],
                "field_multiplier": hro_conformal["calibration"]["field_multiplier"],
            },
            "acceptance_allowed": False,
            "limitation": "two-case historical calibration and below-nominal empirical coverage",
        },
    ]
    return {
        "status": "verified_wp6_acceptance_matrix",
        "matrix": matrix,
        "required_evidence": conservative["required_evidence"],
        "all_engineering_acceptance_disabled": all(not row["acceptance_allowed"] for row in matrix),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "WP6 uncertainty outputs remain descriptive risk signals. Independent calibration, unseen-domain truth, energy semantics and engineering limits are not established.",
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new WP6 acceptance matrix directory")
    source = _load()
    result = _evaluate(source)
    result["source_sha256"] = {
        name: sha(path) for name, path in SOURCES.items()
    }
    output.mkdir(parents=True)
    write(output / "audit.json", result)
    write(output / "protocol.json", {
        "status": "written_before_wp6_acceptance_matrix_verification",
        "source_sha256": result["source_sha256"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    })
    return {
        "status": result["status"],
        "matrix_count": len(result["matrix"]),
        "all_engineering_acceptance_disabled": result["all_engineering_acceptance_disabled"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    current = {name: sha(path) for name, path in SOURCES.items()}
    if current != protocol["source_sha256"] or audit["source_sha256"] != current:
        raise ValueError("WP6 source evidence changed")
    expected = _evaluate(_load())
    for key, value in expected.items():
        if audit[key] != value:
            raise ValueError(f"WP6 acceptance matrix replay mismatch: {key}")
    return {
        "status": "verified_wp6_acceptance_matrix",
        "matrix_count": len(audit["matrix"]),
        "all_engineering_acceptance_disabled": audit["all_engineering_acceptance_disabled"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

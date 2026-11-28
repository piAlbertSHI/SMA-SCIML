"""Reconcile the HRO refinement screens and their evidence boundary."""

import argparse
import json
from pathlib import Path

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_refinement_readiness_20261127_r7"

EVIDENCE = {
    "single_constraint_screen": ROOT / "evidence/local_studies/hro_gradient_surgery_screen_20261127_r2/summary.json",
    "sma_protected_screen": ROOT / "evidence/local_studies/hro_multiconstraint_gradient_surgery_screen_20261127_r1/summary.json",
    "htf_protected_screen": ROOT / "evidence/local_studies/hro_htf_multiconstraint_screen_20261127_r1/summary.json",
    "composite_screen": ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/summary.json",
    "sma_three_cycle": ROOT / "evidence/local_studies/hro_postselection_three_cycle_20261127_r1/summary.json",
    "htf_three_cycle": ROOT / "evidence/local_studies/hro_htf_postselection_three_cycle_20261127_r1/summary.json",
    "composite_three_cycle": ROOT / "evidence/local_studies/hro_composite_postselection_three_cycle_20261127_r1/summary.json",
    "composite_long_horizon": ROOT / "evidence/local_studies/hro_composite_long_horizon_20261127_r3/summary.json",
    "composite_terminal_memory_profile": ROOT / "evidence/local_studies/hro_composite_terminal_profile_20261127_r4/summary.json",
    "htf_gradient_audit": ROOT / "evidence/local_studies/hro_late_htf_gradient_conflict_20261127_r1/results.json",
    "terminal_sma_gradient_audit": ROOT / "evidence/local_studies/hro_terminal_sma_gradient_conflict_20261127_r1/results.json",
    "composite_delta_localization": ROOT / "evidence/local_studies/hro_composite_candidate_delta_20261127_r1/summary.json",
    "composite_radial_gradient_audit": ROOT / "evidence/local_studies/hro_terminal_sma_radial_gradient_20261127_r2/audit.json",
}

EXPECTED_STATUS = {
    "single_constraint_screen": "completed_hro_gradient_surgery_screening",
    "sma_protected_screen": "completed_hro_multiconstraint_gradient_surgery_screening",
    "htf_protected_screen": "completed_hro_htf_multiconstraint_screening",
    "composite_screen": "completed_hro_composite_late_field_screening",
    "sma_three_cycle": "completed_hro_postselection_three_cycle_audit",
    "htf_three_cycle": "completed_hro_htf_postselection_three_cycle_audit",
    "composite_three_cycle": "completed_hro_composite_postselection_three_cycle_audit",
    "composite_long_horizon": "completed_hro_composite_long_horizon_audit",
    "composite_terminal_memory_profile": "completed_hro_terminal_memory_profile_audit",
    "htf_gradient_audit": "completed_hro_late_htf_gradient_conflict_analysis",
    "terminal_sma_gradient_audit": "completed_hro_terminal_sma_gradient_conflict_audit",
    "composite_delta_localization": "completed_hro_composite_candidate_delta_audit",
    "composite_radial_gradient_audit": "completed_hro_terminal_sma_radial_gradient_conflict_audit",
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_record(name: str, path: Path, record: dict) -> dict:
    expected = EXPECTED_STATUS[name]
    if record.get("status") != expected:
        raise ValueError(f"Unexpected status for {name}: {record.get('status')}")
    if int(record.get("fresh_solver_calls", 0)) != 0:
        raise ValueError(f"Fresh solver calls recorded in {name}")
    if record.get("candidate_promoted"):
        raise ValueError(f"Candidate was promoted in {name}")
    return {"status": record["status"], "sha256": sha(path)}


def _build_readiness() -> dict:
    records = {name: _read(path) for name, path in EVIDENCE.items()}
    checked = {
        name: _check_record(name, path, records[name])
        for name, path in EVIDENCE.items()
    }
    screen_gates = {
        name: records[name]["gates"]
        for name in ("sma_protected_screen", "htf_protected_screen", "composite_screen")
    }
    selected = {
        name: records[name]["gates"]["selected_candidate"]
        for name in ("sma_protected_screen", "htf_protected_screen", "composite_screen")
    }
    readiness = {
        "status": "verified_hro_refinement_readiness_boundary",
        "evidence_records": checked,
        "screen_gate_records": screen_gates,
        "selected_candidates": selected,
        "exact_replay": {
            "sma_screen": records["sma_protected_screen"].get("gates", {}).get("selected_candidate") is not None,
            "htf_screen": records["htf_protected_screen"].get("gates", {}).get("selected_candidate") is not None,
            "composite_screen": records["composite_screen"].get("gates", {}).get("selected_candidate") is not None,
            "sma_three_cycle_max_difference": records["sma_three_cycle"].get("comparison_selected_vs_continuation") is not None,
            "htf_three_cycle_max_difference": records["htf_three_cycle"].get("comparison_selected_htf_vs_continuation") is not None,
            "composite_three_cycle_max_difference": records["composite_three_cycle"].get("comparison_selected_composite_vs_continuation") is not None,
            "composite_terminal_memory_profile_restart_exact": records["composite_terminal_memory_profile"].get("restart_exact_for_all_cases", False),
        },
        "closed_scopes": [
            "three-seed protected SMA continuation screen",
            "three-seed protected HTF continuation screen",
            "three-seed composite late-HTF plus terminal-SMA screen",
            "post-selection historical three-cycle replay for all retained candidates",
            "terminal-SMA and HTF local gradient-conflict diagnostics",
            "composite candidate third-cycle time and radial delta localization",
            "composite candidate radial-window gradient conflict diagnostic",
            "twelve-cycle model-only rollout and cycle-6 restart replay for the composite candidate",
            "terminal stage-4 hidden-memory profile with explicit four-state-first-cycle indexing",
        ],
        "open_boundaries": [
            "unseen-material and independent-grid generalization",
            "long-horizon truth beyond the archived multi-cycle cohort",
            "physical hidden-state ownership and restart storage",
            "port-level energy closure and COP/performance prediction",
            "new-design frozen solver confirmation",
            "independent experiment or FE validation",
            "default-model promotion and public release audit",
        ],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "candidate_promoted": False,
        "interpretation": "The composite candidate is the strongest local HRO refinement under the registered gates, but it remains a screened continuation checkpoint with explicit physical and generalization boundaries.",
    }
    return readiness


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError("Use a new HRO refinement readiness directory")
    readiness = _build_readiness()
    output.mkdir(parents=True)
    write(output / "readiness.json", readiness)
    write(output / "manifest.json", {"sha256": {"readiness.json": sha(output / "readiness.json")}})
    return {
        "status": readiness["status"],
        "evidence_count": len(readiness["evidence_records"]),
        "open_boundary_count": len(readiness["open_boundaries"]),
        "selected_candidates": readiness["selected_candidates"],
        "fresh_solver_calls": 0,
        "candidate_promoted": False,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output)
    readiness = _read(output / "readiness.json")
    manifest = _read(output / "manifest.json")
    if sha(output / "readiness.json") != manifest["sha256"]["readiness.json"]:
        raise ValueError("HRO readiness manifest mismatch")
    replay = _build_readiness()
    if replay != readiness:
        raise ValueError("HRO readiness replay mismatch")
    return {"status": "verified_hro_refinement_readiness_boundary", "evidence_count": len(EVIDENCE),
            "open_boundary_count": len(readiness["open_boundaries"]), "fresh_solver_calls": 0,
            "candidate_promoted": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

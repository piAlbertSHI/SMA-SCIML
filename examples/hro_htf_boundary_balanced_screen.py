"""Matched HTF continuation with a low-weight early-boundary objective.

This runner reuses the validated matched-screen implementation while changing
only the auxiliary objective profile. The candidate combines the all-radius
mid-time HTF target with a lower-weight early-outer HTF target. The base joint
and entry-field gradients remain protected, and the historical test cohort is
kept closed during selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import hro_htf_mid_matched_screen as base
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_boundary_balanced_20261128_r2"
CANDIDATES = {
    "matched_continuation_control": 0.0,
    "balanced_mid_early_htf_projection_002": 0.02,
}
ORIGINAL_PROTOCOL = base._protocol
AUXILIARY_OBJECTIVES = (
    {
        "material": "all",
        "channel": 1,
        "field_keys": ["c2s4"],
        "start_fraction": 0.20,
        "end_fraction": 0.60,
        "position_window": [0.0, 1.0],
        "weight": 1.0,
    },
    {
        "material": "all",
        "channel": 1,
        "field_keys": ["c2s4"],
        "start_fraction": 1.0 / 49.0,
        "end_fraction": 0.20,
        "position_window": [0.80, 1.0],
        "weight": 0.15,
    },
)


def _assert_matched_branch_provenance(root: Path, seed: int) -> None:
    control = root / "matched_continuation_control" / f"s{seed}"
    candidate = root / "balanced_mid_early_htf_projection_002" / f"s{seed}"
    control_protocol = json.loads((control / "protocol.json").read_text(encoding="utf-8"))
    candidate_protocol = json.loads((candidate / "protocol.json").read_text(encoding="utf-8"))
    for key in (
        "source_checkpoint_sha256",
        "source_training_state_sha256",
        "appended_updates",
        "batch_cases",
        "learning_rate",
    ):
        if control_protocol.get(key) != candidate_protocol.get(key):
            raise ValueError(f"Matched branch provenance mismatch for seed {seed}: {key}")
    control_history = json.loads((control / "history.json").read_text(encoding="utf-8"))
    candidate_history = json.loads((candidate / "history.json").read_text(encoding="utf-8"))
    if len(control_history) != base.UPDATES or len(candidate_history) != base.UPDATES:
        raise ValueError(f"Matched history update count mismatch for seed {seed}")
    for control_step, candidate_step in zip(control_history, candidate_history):
        for key in ("train_case_ids", "time_indices", "position_indices"):
            if control_step.get(key) != candidate_step.get(key):
                raise ValueError(f"Matched sampling mismatch for seed {seed}, key {key}")


def _protocol(source_protocol: dict, hashes: dict) -> dict:
    original_candidates = base.CANDIDATES
    original_objectives = base.AUXILIARY_OBJECTIVES
    base.CANDIDATES = CANDIDATES
    base.AUXILIARY_OBJECTIVES = AUXILIARY_OBJECTIVES
    try:
        protocol = ORIGINAL_PROTOCOL(source_protocol, hashes)
    finally:
        base.CANDIDATES = original_candidates
        base.AUXILIARY_OBJECTIVES = original_objectives
    protocol.update(
        {
            "experiment": "hro_htf_boundary_balanced_20261128_r2",
            "purpose": (
                "Test whether a low-weight early-outer HTF boundary objective "
                "preserves the mid-time gain without reopening entry and early-window gates."
            ),
            "source_code_sha256": {
                **protocol["source_code_sha256"],
                "examples/hro_htf_boundary_balanced_screen.py": sha(Path(__file__).resolve()),
            },
            "auxiliary_objectives": [dict(objective) for objective in AUXILIARY_OBJECTIVES],
            "candidate_profile": {
                "mid_htf_weight": 1.0,
                "early_outer_htf_weight": 0.15,
            },
        }
    )
    return protocol


def _patched_run(output: Path) -> dict:
    original_candidates = base.CANDIDATES
    original_objectives = base.AUXILIARY_OBJECTIVES
    original_protocol = base._protocol
    original_assert = base._assert_matched_branch_provenance
    base.CANDIDATES = CANDIDATES
    base.AUXILIARY_OBJECTIVES = AUXILIARY_OBJECTIVES
    base._protocol = _protocol
    base._assert_matched_branch_provenance = _assert_matched_branch_provenance
    try:
        return base.run(output)
    finally:
        base.CANDIDATES = original_candidates
        base.AUXILIARY_OBJECTIVES = original_objectives
        base._protocol = original_protocol
        base._assert_matched_branch_provenance = original_assert


def _patched_verify(output: Path) -> dict:
    original_candidates = base.CANDIDATES
    original_objectives = base.AUXILIARY_OBJECTIVES
    original_assert = base._assert_matched_branch_provenance
    base.CANDIDATES = CANDIDATES
    base.AUXILIARY_OBJECTIVES = AUXILIARY_OBJECTIVES
    base._assert_matched_branch_provenance = _assert_matched_branch_provenance
    try:
        return base.verify(output)
    finally:
        base.CANDIDATES = original_candidates
        base.AUXILIARY_OBJECTIVES = original_objectives
        base._assert_matched_branch_provenance = original_assert


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = _patched_verify(args.output) if args.verify_only else _patched_run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

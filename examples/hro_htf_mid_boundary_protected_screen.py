"""Screen a mid-time HTF update while protecting the early outer boundary.

This study reuses the stronger 0.05 mid-time continuation budget and adds a
full-material early-outer HTF objective to the protected-gradient set.  The
matched continuation control remains the selection reference.  Existing data
and checkpoints are used, with no physical-solver calls and no historical test
opening.
"""

import argparse
import json
from pathlib import Path

from . import hro_htf_mid_strength_screen as base
from .multicycle_multistep import ROOT


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_mid_boundary_protected_20261128_r1"
CANDIDATES = {
    "matched_continuation_control": 0.0,
    "matched_mid_htf_projection_005_boundary_protected": 0.05,
}
PROTECTED_AUXILIARY_OBJECTIVES = (
    {
        "material": "all",
        "channel": 1,
        "field_keys": ["c2s4"],
        "start_fraction": 1.0 / 49.0,
        "end_fraction": 0.20,
        "position_window": [0.80, 1.00],
        "weight": 1.0,
    },
)
EXPERIMENT_NAME = "hro_htf_mid_boundary_protected_20261128_r1"


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    return base.run(
        output=output,
        candidates=CANDIDATES,
        protected_auxiliary_objectives=PROTECTED_AUXILIARY_OBJECTIVES,
        experiment_name=EXPERIMENT_NAME,
        runner_path=Path(__file__),
    )


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    protocol = json.loads((Path(output) / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("experiment") != EXPERIMENT_NAME:
        raise ValueError("Unexpected boundary-protected experiment name")
    if protocol.get("protected_field_objectives") != list(PROTECTED_AUXILIARY_OBJECTIVES):
        raise ValueError("Boundary protection protocol changed")
    return base.verify(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

"""Screen a mid-time HTF update while protecting the recAS entry path.

This continuation keeps the early-outer HTF boundary protection from the
previous diagnostic and adds a full-radial recAS HTF entry objective to the
protected-gradient set. It uses the matched existing-data continuation
budget, keeps the candidate exploratory and makes no physical-solver calls.
"""

import argparse
import json
from pathlib import Path

from . import hro_htf_mid_strength_screen as base
from .multicycle_multistep import ROOT


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_mid_recas_entry_protected_20261129_r1"
CANDIDATES = {
    "matched_continuation_control": 0.0,
    "matched_mid_htf_projection_005_recas_entry_protected": 0.05,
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
    {
        "material": "recAS",
        "channel": 1,
        "field_keys": ["c2s4"],
        "start_fraction": 0.0,
        "end_fraction": 0.0,
        "position_window": [0.0, 1.0],
        "weight": 1.0,
    },
)
EXPERIMENT_NAME = "hro_htf_mid_recas_entry_protected_20261129_r1"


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
        raise ValueError("Unexpected recAS-entry-protected experiment name")
    if protocol.get("protected_field_objectives") != list(PROTECTED_AUXILIARY_OBJECTIVES):
        raise ValueError("recAS entry protection protocol changed")
    return base.verify(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

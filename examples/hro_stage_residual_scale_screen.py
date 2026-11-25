"""Screen smaller stage-specific HTF residual decoder amplitudes.

This one-seed internal screen keeps the fixed 6/2 split and does not open the
sealed test cohort. It is a diagnostic before any three-seed confirmation.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .hro_decoder_head_ablation import run, verify
from .hro_temporal_profile_ablation import BASE
from .multicycle_multistep import ROOT


SCALE_CANDIDATES = {
    "protected_state_control": copy.deepcopy(BASE),
    "fluid_separated_balanced": {
        **copy.deepcopy(BASE),
        "decoder_fluid_head": True,
    },
    "fluid_stage_residual_scale_005": {
        **copy.deepcopy(BASE),
        "decoder_fluid_stage_residual_head": True,
        "decoder_fluid_residual_scale": 0.05,
    },
    "fluid_stage_residual_scale_010": {
        **copy.deepcopy(BASE),
        "decoder_fluid_stage_residual_head": True,
        "decoder_fluid_residual_scale": 0.10,
    },
    "fluid_stage_residual_scale_015": {
        **copy.deepcopy(BASE),
        "decoder_fluid_stage_residual_head": True,
        "decoder_fluid_residual_scale": 0.15,
    },
}

DEFAULT = ROOT / "evidence/experiments/hro_stage_residual_scale_screen_20261126"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--batch-cases", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        result = verify(args.output)
    else:
        result = run(
            args.output,
            updates=args.updates,
            batch_cases=args.batch_cases,
            lr=args.lr,
            seeds=(20261121,),
            candidate_settings=SCALE_CANDIDATES,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

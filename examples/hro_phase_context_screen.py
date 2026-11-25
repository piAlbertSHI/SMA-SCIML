"""Screen a decoder-only phase-context residual on the existing HRO split.

The branch exposes compact phase-front summaries to the coordinate decoder
while leaving the explicit state transition and recurrent memory unchanged.
It is a low-cost internal diagnostic and does not call the physical solver.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .hro_decoder_head_ablation import run, verify
from .hro_temporal_profile_ablation import BASE
from .multicycle_multistep import ROOT


SCREEN_BASE = copy.deepcopy(BASE)
CANDIDATES = {
    "protected_state_control": {
        **copy.deepcopy(SCREEN_BASE),
        "decoder_phase_context": False,
    },
    "phase_context_residual_025": {
        **copy.deepcopy(SCREEN_BASE),
        "decoder_phase_context": True,
        "decoder_phase_context_scale": 0.25,
        "decoder_phase_context_zero_init": True,
    },
    "phase_context_residual_050": {
        **copy.deepcopy(SCREEN_BASE),
        "decoder_phase_context": True,
        "decoder_phase_context_scale": 0.50,
        "decoder_phase_context_zero_init": True,
    },
}

DEFAULT = ROOT / "evidence/experiments/hro_phase_context_screen_20261126"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--batch-cases", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = (
        verify(args.output)
        if args.verify_only
        else run(
            args.output,
            updates=args.updates,
            batch_cases=args.batch_cases,
            lr=args.lr,
            seeds=(20261121,),
            candidate_settings=CANDIDATES,
        )
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

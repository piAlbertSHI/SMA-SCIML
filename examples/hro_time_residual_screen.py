"""Screen a zero-entry, time-gated HTF residual decoder on existing data."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .hro_decoder_head_ablation import run, verify
from .hro_temporal_profile_ablation import BASE
from .multicycle_multistep import ROOT


CANDIDATES = {
    "protected_state_control": copy.deepcopy(BASE),
    "fluid_time_residual_025": {
        **copy.deepcopy(BASE),
        "decoder_fluid_time_residual_head": True,
        "decoder_fluid_residual_scale": 0.25,
    },
}
DEFAULT = ROOT / "evidence/experiments/hro_time_residual_screen_20261126"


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
        else run(args.output, updates=args.updates, batch_cases=args.batch_cases,
                  lr=args.lr, seeds=(20261121,), candidate_settings=CANDIDATES)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Screen HTF4 state-block weighting on the selected fluid decoder path."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .hro_decoder_head_ablation import BASE, run, verify
from .multicycle_multistep import ROOT


SELECTED_BASE = {**copy.deepcopy(BASE), "decoder_fluid_head": True}
CANDIDATES = {
    "protected_state_control": copy.deepcopy(SELECTED_BASE),
    "fluid_htf4_state_light": {
        **copy.deepcopy(SELECTED_BASE),
        "state_block_weights": [1.0, 1.0, 3.0, 1.0, 1.0, 2.5, 2.5, 1.25],
    },
    "fluid_htf4_state_moderate": {
        **copy.deepcopy(SELECTED_BASE),
        "state_block_weights": [1.0, 1.0, 3.5, 1.0, 1.0, 2.5, 2.5, 1.25],
    },
}
DEFAULT = ROOT / "evidence/experiments/hro_htf4_state_weight_screen_20261126"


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
            candidate_settings=CANDIDATES,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Low-cost screen coupling SMA late weighting with an HTF entry anchor."""

import argparse
import copy
import json
from pathlib import Path

from .hro_temporal_profile_ablation import BASE, run, verify
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


CANDIDATES = {
    "protected_state_control": {**copy.deepcopy(BASE), "late_time_weight": 0.0},
    "sma_late_htf_entry_micro": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.10,
        "late_time_channel_weights": [1.0, 0.0],
        "entry_time_weight": 0.75,
        "entry_time_channel_weights": [0.0, 1.0],
        "entry_field_weight": 0.25,
    },
    "sma_late_htf_entry_small": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.15,
        "late_time_channel_weights": [1.0, 0.0],
        "entry_time_weight": 1.0,
        "entry_time_channel_weights": [0.0, 1.0],
        "entry_field_weight": 0.50,
    },
}
TINY_CANDIDATES = {
    "protected_state_control": {**copy.deepcopy(BASE), "late_time_weight": 0.0},
    "sma_late_htf_entry_tiny": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.15,
        "late_time_channel_weights": [1.0, 0.0],
        "entry_time_weight": 0.20,
        "entry_time_channel_weights": [0.0, 1.0],
        "entry_field_weight": 0.10,
    },
}


DEFAULT = ROOT / "evidence/experiments/hro_temporal_sma_late_htf_entry_screen_20261127_r1"
SEEDS = (20261121,)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--batch-cases", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--profile-set", choices=("all", "tiny"), default="all")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    candidate_settings = CANDIDATES if args.profile_set == "all" else TINY_CANDIDATES
    experiment_name = f"hro_temporal_sma_late_htf_entry_screen_20261127_{args.profile_set}"
    if args.verify_only:
        result = verify(args.output)
    else:
        result = run(
            args.output,
            args.updates,
            args.batch_cases,
            args.lr,
            candidate_settings=candidate_settings,
            experiment_name=experiment_name,
            source_hashes={
                "examples/hro_temporal_sma_late_htf_entry_screen.py": sha(Path(__file__)),
            },
            seeds=SEEDS,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

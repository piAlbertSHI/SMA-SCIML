"""Low-cost staged late-time weighting screen under protected-state gates."""

import argparse
import copy
import json
from pathlib import Path

from .hro_temporal_profile_ablation import BASE, run, verify
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


STAGED_SCHEDULE = [
    {
        "until_fraction": 0.60,
        "late_time_weight": 0.0,
        "late_time_channel_weights": [1.0, 0.0],
    },
    {
        "until_fraction": 1.0,
        "late_time_weight": 0.15,
        "late_time_channel_weights": [1.0, 0.0],
    },
]
STAGED_LIGHT_SCHEDULE = [
    {
        "until_fraction": 0.60,
        "late_time_weight": 0.0,
        "late_time_channel_weights": [1.0, 0.0],
    },
    {
        "until_fraction": 1.0,
        "late_time_weight": 0.10,
        "late_time_channel_weights": [1.0, 0.0],
    },
]
CANDIDATES = {
    "protected_state_control": {**copy.deepcopy(BASE), "late_time_weight": 0.0},
    "protected_state_sma_late_staged_light": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.0,
        "late_time_channel_weights": [1.0, 0.0],
        "loss_schedule": STAGED_LIGHT_SCHEDULE,
    },
    "protected_state_sma_late_staged_entry_field": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.0,
        "late_time_channel_weights": [1.0, 0.0],
        "entry_field_weight": 0.10,
        "loss_schedule": STAGED_LIGHT_SCHEDULE,
    },
    "protected_state_sma_late_staged_sma_entry": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.0,
        "late_time_channel_weights": [1.0, 0.0],
        "entry_time_weight": 0.10,
        "entry_time_channel_weights": [1.0, 0.0],
        "loss_schedule": STAGED_LIGHT_SCHEDULE,
    },
    "protected_state_sma_late_staged": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.0,
        "late_time_channel_weights": [1.0, 0.0],
        "loss_schedule": STAGED_SCHEDULE,
    },
}
DEFAULT = ROOT / "evidence/experiments/hro_temporal_staged_late_profile_20261127_r1"
SEEDS = (20261121,)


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
            args.updates,
            args.batch_cases,
            args.lr,
            candidate_settings=CANDIDATES,
            experiment_name="hro_temporal_staged_late_profile_20261127_r1",
            source_hashes={
                "examples/hro_temporal_staged_late_profile.py": sha(Path(__file__)),
            },
            seeds=SEEDS,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

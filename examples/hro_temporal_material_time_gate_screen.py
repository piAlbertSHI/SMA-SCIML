"""Screen additive material-conditional late-SMA supervision under protected-state gates."""

import argparse
import copy
import json
from pathlib import Path

from .hro_temporal_profile_ablation import BASE, run, verify
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


UPDATES = 120
BATCH_CASES = 2
LR = 0.0003
EXPERIMENT_NAME = "hro_temporal_material_additive_sma_screen_20261127_r1"
DEFAULT = ROOT / "evidence/experiments" / EXPERIMENT_NAME
CANDIDATES = {
    "protected_state_control": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.0,
        "late_time_additive_weight": 0.0,
    },
    "protected_state_recas_additive_sma_light": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.0,
        "late_time_additive_weight": 0.05,
        "late_time_additive_start": 0.50,
        "late_time_additive_channel_weights": [1.0, 0.0],
        "late_time_additive_sample_weights": {"recA": 0.0, "recAS": 1.0},
    },
    "protected_state_recas_additive_sma_moderate": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.0,
        "late_time_additive_weight": 0.10,
        "late_time_additive_start": 0.50,
        "late_time_additive_channel_weights": [1.0, 0.0],
        "late_time_additive_sample_weights": {"recA": 0.0, "recAS": 1.0},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--batch-cases", type=int, default=BATCH_CASES)
    parser.add_argument("--lr", type=float, default=LR)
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
            experiment_name=EXPERIMENT_NAME,
            source_hashes={
                "examples/hro_temporal_material_time_gate_screen.py": sha(Path(__file__)),
            },
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

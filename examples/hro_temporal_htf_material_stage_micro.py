"""Screen smaller recAS-only stage-4 HTF weights after the guarded trial."""

import argparse
import copy
import json
from pathlib import Path

from .hro_temporal_profile_ablation import BASE, run, verify
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


CANDIDATES = {
    "protected_state_control": {**copy.deepcopy(BASE), "late_time_weight": 0.0},
    "protected_state_recas_htf_stage4_tiny": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.05,
        "late_time_channel_weights": [0.0, 1.0],
        "material_field_stage_weights": {
            "recA": [1.0, 1.0, 1.0, 1.0],
            "recAS": [1.0, 1.05, 1.0, 1.15],
        },
    },
    "protected_state_recas_htf_stage4_small": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.075,
        "late_time_channel_weights": [0.0, 1.0],
        "material_field_stage_weights": {
            "recA": [1.0, 1.0, 1.0, 1.0],
            "recAS": [1.0, 1.08, 1.0, 1.20],
        },
    },
}

DEFAULT = ROOT / "evidence/experiments/hro_temporal_htf_material_stage_micro_20261124"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--updates", type=int, default=120)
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
            experiment_name="hro_temporal_htf_material_stage_micro_20261124",
            source_hashes={"examples/hro_temporal_htf_material_stage_micro.py": sha(Path(__file__))},
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

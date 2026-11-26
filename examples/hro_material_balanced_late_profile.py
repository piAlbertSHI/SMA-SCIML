"""Screen material-balanced late-time HRO objectives on the fixed internal split."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .hro_temporal_profile_ablation import BASE as TEMPORAL_BASE
from .hro_temporal_profile_ablation import run as run_temporal_screen
from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/experiments/hro_temporal_material_balanced_20261126_r1"
BASE = copy.deepcopy(TEMPORAL_BASE)
CANDIDATES = {
    "protected_state_control": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.0,
    },
    "late_light_recA_guard": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.25,
        "material_field_channel_weights": {"recA": [1.0, 1.0], "recAS": [1.0, 1.5]},
    },
    "late_light_recA_balanced": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.25,
        "material_field_channel_weights": {"recA": [1.0, 1.25], "recAS": [1.0, 1.5]},
    },
    "late_moderate_recA_guard": {
        **copy.deepcopy(BASE),
        "late_time_weight": 0.5,
        "material_field_channel_weights": {"recA": [1.0, 1.0], "recAS": [1.0, 1.5]},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--batch-cases", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()
    result = run_temporal_screen(
        output=args.output,
        updates=args.updates,
        batch_cases=args.batch_cases,
        lr=args.lr,
        candidate_settings=CANDIDATES,
        experiment_name="hro_temporal_material_balanced_20261126_r1",
        source_hashes={
            "examples/hro_material_balanced_late_profile.py": sha(ROOT / "examples/hro_material_balanced_late_profile.py"),
        },
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Screen matched HTF continuation with material-stratified mini-batches.

Each two-case training batch contains one recA and one recAS fitting case.
The mid-time HTF objective and both boundary protections remain unchanged, so
this study isolates sampling coverage as the next source of seed-wise
variation. It uses existing checkpoints and data only.
"""

import argparse
import json
from pathlib import Path

from . import hro_htf_mid_recas_entry_protected_screen as protected
from . import hro_htf_mid_strength_screen as base
from .multicycle_multistep import ROOT


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_mid_material_stratified_20261129_r1"
CANDIDATES = {
    "matched_continuation_control": 0.0,
    "matched_mid_htf_projection_005_material_stratified": 0.05,
}
PROTECTED_AUXILIARY_OBJECTIVES = protected.PROTECTED_AUXILIARY_OBJECTIVES
EXPERIMENT_NAME = "hro_htf_mid_material_stratified_20261129_r1"


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    return base.run(
        output=output,
        candidates=CANDIDATES,
        protected_auxiliary_objectives=PROTECTED_AUXILIARY_OBJECTIVES,
        experiment_name=EXPERIMENT_NAME,
        runner_path=Path(__file__),
        batch_sampling="material_stratified",
    )


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    root = Path(output)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("experiment") != EXPERIMENT_NAME:
        raise ValueError("Unexpected material-stratified experiment name")
    if protocol.get("batch_sampling") != "material_stratified":
        raise ValueError("Material-stratified sampling protocol changed")
    if protocol.get("protected_field_objectives") != list(PROTECTED_AUXILIARY_OBJECTIVES):
        raise ValueError("Material-stratified protection protocol changed")
    return base.verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

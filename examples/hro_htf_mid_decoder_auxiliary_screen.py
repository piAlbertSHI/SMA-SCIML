"""Screen a decoder-local HTF mid-time continuation.

The auxiliary HTF objective is restricted to the decoder parameter block while
the joint objective continues to update the complete operator. Material-
stratified batches, early-outer protection and recAS entry protection are kept
from the preceding low-dose screen. The candidate is diagnostic and cannot
promote a default checkpoint.
"""

import argparse
import json
from pathlib import Path

from . import hro_htf_mid_strength_screen as base
from .hro_internal_validation import FIT_CASE_IDS, VALIDATION_CASE_IDS
from .multicycle_multistep import ROOT


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_htf_mid_decoder_auxiliary_20261129_r1"
CANDIDATES = {
    "matched_continuation_control": 0.0,
    "mid_htf_decoder_projection_005": 0.05,
}
PROTECTED_AUXILIARY_OBJECTIVES = (
    {
        "material": "all",
        "channel": 1,
        "field_keys": ["c2s4"],
        "start_fraction": 1.0 / 49.0,
        "end_fraction": 0.20,
        "position_window": [0.80, 1.00],
        "weight": 1.0,
    },
    {
        "material": "recAS",
        "channel": 1,
        "field_keys": ["c2s4"],
        "start_fraction": 0.0,
        "end_fraction": 0.0,
        "position_window": [0.0, 1.0],
        "weight": 1.0,
    },
)
EXPERIMENT_NAME = "hro_htf_mid_decoder_auxiliary_20261129_r1"
AUXILIARY_PARAMETER_MODULES = ("decoder",)


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    return base.run(
        output=output,
        candidates=CANDIDATES,
        protected_auxiliary_objectives=PROTECTED_AUXILIARY_OBJECTIVES,
        experiment_name=EXPERIMENT_NAME,
        runner_path=Path(__file__),
        batch_sampling="material_stratified",
        auxiliary_parameter_modules=AUXILIARY_PARAMETER_MODULES,
    )


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    root = Path(output)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("experiment") != EXPERIMENT_NAME:
        raise ValueError("Unexpected decoder-local experiment name")
    if protocol.get("batch_sampling") != "material_stratified":
        raise ValueError("Material-stratified sampling protocol changed")
    if protocol.get("auxiliary_parameter_modules") != list(AUXILIARY_PARAMETER_MODULES):
        raise ValueError("Decoder-local auxiliary parameter scope changed")
    if protocol.get("protected_field_objectives") != list(PROTECTED_AUXILIARY_OBJECTIVES):
        raise ValueError("Protected objective protocol changed")
    if protocol.get("fit_case_ids") != list(FIT_CASE_IDS):
        raise ValueError("Fit case split changed")
    if protocol.get("validation_case_ids") != list(VALIDATION_CASE_IDS):
        raise ValueError("Validation case split changed")
    return base.verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

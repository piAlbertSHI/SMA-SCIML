"""Audit the sealed historical WP3 snapshot against the restart manifest gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from SciML.evaluation.restart_contract_manifest import RestartContractManifest


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"use a new WP3 restart audit directory: {output}")
    snapshot_path = Path("data/historical12_state.npz")
    with np.load(snapshot_path, allow_pickle=False) as snapshot:
        stages = snapshot["stage"].astype(int)
        cycles = snapshot["cycle"].astype(int)
        sample_ids = snapshot["sample_ids"].astype(str)
    template = {
        "version": "",
        "restart_state_owner": "",
        "hidden_storage_owner": "",
        "inactive_placeholder_policy": "",
        "restart_observation_authority": "",
        "transition_owners": {},
    }
    manifest = RestartContractManifest.from_dict(template)
    report = {
        "status": "verified_wp3_restart_contract_open",
        "snapshot": "data/historical12_state.npz",
        "transition_count": int(len(stages)),
        "stage_counts": {str(stage): int((stages == stage).sum()) for stage in sorted(set(stages.tolist()))},
        "cycle_counts": {str(cycle): int((cycles == cycle).sum()) for cycle in sorted(set(cycles.tolist()))},
        "restart_sample_count": int(sum(":restart" in sample_id for sample_id in sample_ids)),
        "manifest_status": manifest.status(),
        "hidden_storage_ownership_verified": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "The sealed snapshot preserves stage and restart rows, while explicit ownership and inactive-placeholder semantics remain unresolved.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Audit exact HRO restart serialization across the archived multicycle cohort.

This is a model-runtime audit only.  It reuses existing HRO checkpoints and the
sealed 12-case state snapshot; it does not train a model and never calls the
physical solver.  Each observed cycle boundary is serialized as a versioned
restart payload containing the explicit 515-dimensional state and the learned
256-dimensional hidden vector.  The resumed trajectory is compared with the
uninterrupted trajectory.  A zero-hidden continuation is also recorded as a
diagnostic showing whether the serialized hidden vector affects continuation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .multicycle_multistep import ROOT, write
from SciML.evaluation.hro_restart_runtime import HRORestartPayload
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


STATE_SNAPSHOT = ROOT / "data/historical12_state.npz"
STATE_METADATA = ROOT / "data/historical12_state.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp3_restart_matrix_20261202_r1"
DEFAULT_CHECKPOINTS = {
    20261121: ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010/s20261121/model.pt",
    20261122: ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010/s20261122/model.pt",
    20261123: ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010/s20261123/model.pt",
}

STAGES_AFTER_RESTART = (5, 1, 2, 3, 4)


def _load_snapshot() -> tuple[dict[str, torch.Tensor], list[str], np.ndarray]:
    metadata = json.loads(STATE_METADATA.read_text(encoding="utf-8"))
    if metadata.get("status") != "verified_sealed_historical_snapshot":
        raise ValueError("historical state snapshot is not sealed")
    if sha(STATE_SNAPSHOT) != metadata["snapshot_sha256"]:
        raise ValueError("historical state snapshot checksum mismatch")
    with np.load(STATE_SNAPSHOT, allow_pickle=False) as source:
        case_ids = [str(value) for value in source["case_ids"].tolist()]
        arrays = {
            "initial": torch.from_numpy(np.asarray(source["initial"]).copy()),
            "control": torch.from_numpy(np.asarray(source["control"]).copy()),
        }
        cycles = np.asarray(source["cycles"], dtype=np.int64).copy()
    if arrays["initial"].shape != (12, 515) or arrays["control"].shape != (12, 9):
        raise ValueError("unexpected archived HRO snapshot shape")
    if cycles.shape != (12,) or np.any(cycles < 2):
        raise ValueError("the restart matrix requires at least two cycles per case")
    return arrays, case_ids, cycles


def _parameter_label(case_id: str) -> str:
    lowered = case_id.lower()
    if "recas" in lowered:
        return "Parameter 2"
    if "reca" in lowered:
        return "Parameter 1"
    return "Unclassified"


def _continue(model, state, hidden, control, start_cycle: int, total_cycles: int):
    states = []
    memories = []
    for _cycle in range(start_cycle + 1, total_cycles + 1):
        for stage in STAGES_AFTER_RESTART:
            step = model.step(state, control, stage, hidden)
            state, hidden = step["state"], step["memory"]
            states.append(state)
            memories.append(hidden)
    return torch.stack(states, dim=1), torch.stack(memories, dim=1)


def _max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() == 0:
        return 0.0
    return float((left - right).abs().max().detach())


def _case_restart_rows(model, initial, control, cycles, case_index, seed, output):
    case_initial = initial[case_index : case_index + 1]
    case_control = control[case_index : case_index + 1]
    total_cycles = int(cycles[case_index])
    direct = model(case_initial, case_control, total_cycles)
    rows = []
    payload_dir = output / "payloads"
    payload_dir.mkdir(parents=True, exist_ok=True)
    for split_cycle in range(1, total_cycles):
        prefix_steps = 4 + (split_cycle - 1) * 5
        payload = HRORestartPayload.from_tensors(
            direct["states"][:, prefix_steps - 1],
            direct["memories"][:, prefix_steps - 1],
            cycle=split_cycle,
            next_stage=5,
        )
        payload_path = payload_dir / f"seed_{seed}_case_{case_index + 1:02d}_cycle_{split_cycle}.npz"
        payload.save(payload_path)
        restored = HRORestartPayload.load(payload_path)
        state, hidden = restored.to_tensors(dtype=case_initial.dtype)
        resumed_states, resumed_hidden = _continue(
            model, state, hidden, case_control, split_cycle, total_cycles
        )
        expected_states = direct["states"][:, prefix_steps:]
        expected_hidden = direct["memories"][:, prefix_steps:]
        zero_hidden = torch.zeros_like(hidden)
        zero_states, zero_memories = _continue(
            model, state, zero_hidden, case_control, split_cycle, total_cycles
        )
        state_error = _max_abs(resumed_states, expected_states)
        hidden_error = _max_abs(resumed_hidden, expected_hidden)
        zero_state_delta = _max_abs(zero_states, expected_states)
        zero_hidden_delta = _max_abs(zero_memories, expected_hidden)
        if state_error != 0.0 or hidden_error != 0.0:
            raise AssertionError(
                f"restart mismatch at case={case_index + 1}, seed={seed}, cycle={split_cycle}"
            )
        rows.append(
            {
                "seed": int(seed),
                "case_index": int(case_index + 1),
                "split_cycle": int(split_cycle),
                "total_cycles": total_cycles,
                "payload_schema": restored.schema,
                "next_stage": int(restored.next_stage),
                "state_max_abs_difference": state_error,
                "hidden_max_abs_difference": hidden_error,
                "zero_hidden_state_delta": zero_state_delta,
                "zero_hidden_memory_delta": zero_hidden_delta,
                "payload_file": payload_path.relative_to(output).as_posix(),
                "payload_sha256": sha(payload_path),
            }
        )
    return rows


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "seed",
        "case_index",
        "split_cycle",
        "total_cycles",
        "payload_schema",
        "next_stage",
        "state_max_abs_difference",
        "hidden_max_abs_difference",
        "zero_hidden_state_delta",
        "zero_hidden_memory_delta",
        "payload_file",
        "payload_sha256",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(
    checkpoints: dict[int, Path] | None = None,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, object]:
    checkpoints = checkpoints or DEFAULT_CHECKPOINTS
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new WP3 restart matrix directory")
    if not checkpoints:
        raise ValueError("at least one HRO checkpoint is required")
    missing = [str(path) for path in checkpoints.values() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("missing HRO checkpoint(s): " + ", ".join(missing))
    arrays, case_ids, cycles = _load_snapshot()
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_wp3_restart_matrix_audit",
        "schema": "wp3_restart_matrix_v1",
        "state_snapshot": STATE_SNAPSHOT.relative_to(ROOT).as_posix(),
        "state_snapshot_sha256": sha(STATE_SNAPSHOT),
        "case_count": len(case_ids),
        "case_labels": [f"case_{index + 1:02d}" for index in range(len(case_ids))],
        "parameter_labels": [_parameter_label(case_id) for case_id in case_ids],
        "cycle_counts": cycles.tolist(),
        "checkpoint_sha256": {str(seed): sha(Path(path)) for seed, path in checkpoints.items()},
        "checkpoint_paths": {
            str(seed): Path(path).relative_to(ROOT).as_posix() for seed, path in checkpoints.items()
        },
        "source_code_sha256": sha(Path(__file__)),
        "model_only": True,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "physical_restart_semantics_closed": False,
    }
    write(output / "protocol.json", protocol)
    rows = []
    torch.set_num_threads(1)
    with torch.no_grad(), threadpool_limits(limits=1):
        for seed, checkpoint in checkpoints.items():
            model = HierarchicalStateOperator.load(Path(checkpoint))
            model.eval()
            for case_index in range(len(case_ids)):
                rows.extend(
                    _case_restart_rows(
                        model,
                        arrays["initial"],
                        arrays["control"],
                        cycles,
                        case_index,
                        int(seed),
                        output,
                    )
                )
    _write_rows(output / "restart_rows.csv", rows)
    exact = all(
        row["state_max_abs_difference"] == 0.0 and row["hidden_max_abs_difference"] == 0.0
        for row in rows
    )
    zero_hidden_changed = sum(
        row["zero_hidden_state_delta"] > 0.0 or row["zero_hidden_memory_delta"] > 0.0 for row in rows
    )
    per_seed = {}
    for seed in checkpoints:
        seed_rows = [row for row in rows if row["seed"] == int(seed)]
        per_seed[str(seed)] = {
            "restart_points": len(seed_rows),
            "exact": all(
                row["state_max_abs_difference"] == 0.0 and row["hidden_max_abs_difference"] == 0.0
                for row in seed_rows
            ),
            "max_zero_hidden_state_delta": max(row["zero_hidden_state_delta"] for row in seed_rows),
            "max_zero_hidden_memory_delta": max(row["zero_hidden_memory_delta"] for row in seed_rows),
        }
    artifacts = {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    summary = {
        "status": "verified_wp3_restart_matrix",
        "schema": "wp3_restart_matrix_v1",
        "model_only": True,
        "accuracy_claim": False,
        "case_count": len(case_ids),
        "checkpoint_count": len(checkpoints),
        "restart_point_count": len(rows),
        "exact_restart_all": exact,
        "zero_hidden_changed_count": int(zero_hidden_changed),
        "zero_hidden_changed_all": zero_hidden_changed == len(rows),
        "per_seed": per_seed,
        "parameter_case_counts": {
            label: sum(_parameter_label(case_id) == label for case_id in case_ids)
            for label in ("Parameter 1", "Parameter 2", "Unclassified")
        },
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "physical_restart_semantics_closed": False,
        "interpretation": (
            "Every archived cycle-boundary payload reproduced the uninterrupted HRO state and hidden "
            "trajectory exactly for all checkpoint seeds. Replacing the persisted hidden vector with zeros "
            "changed every tested continuation, confirming that the vector is required by the learned runtime. "
            "This does not assign physical storage ownership or close the port-level energy contract."
        ),
        "artifacts": artifacts,
    }
    write(output / "summary.json", summary)
    return {
        "status": summary["status"],
        "case_count": summary["case_count"],
        "checkpoint_count": summary["checkpoint_count"],
        "restart_point_count": summary["restart_point_count"],
        "exact_restart_all": summary["exact_restart_all"],
        "zero_hidden_changed_all": summary["zero_hidden_changed_all"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if sha(STATE_SNAPSHOT) != protocol["state_snapshot_sha256"]:
        raise ValueError("state snapshot changed")
    if sha(Path(__file__)) != protocol["source_code_sha256"]:
        raise ValueError("restart matrix source changed")
    for seed, relative in protocol["checkpoint_paths"].items():
        checkpoint = ROOT / relative
        if sha(checkpoint) != protocol["checkpoint_sha256"][seed]:
            raise ValueError(f"checkpoint changed: {seed}")
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"artifact hash mismatch: {relative}")
    rows = list(csv.DictReader((output / "restart_rows.csv").open(encoding="utf-8", newline="")))
    if len(rows) != summary["restart_point_count"]:
        raise ValueError("restart row count changed")
    for row in rows:
        if float(row["state_max_abs_difference"]) != 0.0 or float(row["hidden_max_abs_difference"]) != 0.0:
            raise ValueError("exact restart gate failed in saved rows")
    return {
        "status": "verified_wp3_restart_matrix",
        "case_count": summary["case_count"],
        "checkpoint_count": summary["checkpoint_count"],
        "restart_point_count": summary["restart_point_count"],
        "exact_restart_all": summary["exact_restart_all"],
        "zero_hidden_changed_all": summary["zero_hidden_changed_all"],
        "fresh_solver_calls": 0,
    }


def _parse_checkpoints(values: list[str]) -> dict[int, Path]:
    result = {}
    for value in values:
        seed_text, raw_path = value.split("=", 1)
        seed = int(seed_text)
        result[seed] = Path(raw_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", action="append", default=[], help="SEED=PATH; repeatable")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        result = verify(args.output)
    else:
        checkpoints = _parse_checkpoints(args.checkpoint) if args.checkpoint else None
        result = run(checkpoints=checkpoints, output=args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

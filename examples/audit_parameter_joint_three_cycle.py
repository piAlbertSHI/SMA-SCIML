"""Audit the joint parameter readout on the archived three-cycle test cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .formal_hierarchical import cohorts
from .multicycle_multistep import ROOT, data, write
from SciML.models.v12.multistep_historical import sha
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


SEEDS = (20261121, 20261122, 20261123)
BASELINE_ROOT = ROOT / "evidence/local_studies/hro_composite_late_field_screen_20261127_r1/composite_projection_010"
JOINT_ROOT = ROOT / "evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r1"


def _material(case_id: str) -> str:
    return "recAS" if "_recas_" in case_id.lower() else "recA"


def _material_features(case_ids: list[str], model: HierarchicalStateOperator) -> torch.Tensor | None:
    if not model.config.decoder_material_solid_stage_expert_residual_head:
        return None
    return torch.tensor(
        [[0.0, 1.0] if _material(case_id) == "recAS" else [1.0, 0.0] for case_id in case_ids],
        dtype=torch.float64,
    )


def _infer(model: HierarchicalStateOperator, snapshot: dict) -> dict[str, np.ndarray]:
    state_map: dict[tuple[int, int, int], np.ndarray] = {}
    field_map: dict[tuple[int, int, int], np.ndarray] = {}
    times = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    positions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        for case_index in np.flatnonzero(snapshot["split"] == "test"):
            case_ids = [str(snapshot["case_ids"][case_index])]
            result = model(
                torch.tensor(snapshot["initial"][case_index:case_index + 1]),
                torch.tensor(snapshot["control"][case_index:case_index + 1]),
                int(snapshot["cycles"][case_index]),
                times=times,
                positions=positions,
                material_features=_material_features(case_ids, model),
            )
            for key, value in zip(result["keys"], result["states"][0].numpy()):
                state_map[(int(case_index), *key)] = value
            for key, value in zip(result["field_keys"], result["fields"][0].numpy()):
                field_map[(int(case_index), *key)] = value
    state_test = snapshot["split"][snapshot["case_index"]] == "test"
    state_keys = list(zip(snapshot["case_index"][state_test], snapshot["cycle"][state_test], snapshot["stage"][state_test]))
    field_keys = list(zip(snapshot["field_case_index"], snapshot["field_cycle"], snapshot["field_stage"]))
    states = np.stack([state_map[key] for key in state_keys])
    fields = np.stack([field_map[key] for key in field_keys])
    if not np.isfinite(states).all() or not np.isfinite(fields).all():
        raise ValueError("Non-finite historical replay")
    return {"state": states, "field": fields}


def _c3s4_by_parameter(prediction: dict[str, np.ndarray], snapshot: dict) -> dict:
    fixed = np.flatnonzero((snapshot["split"] == "test") & (snapshot["cycles"] == 3))
    field_mask = (
        np.isin(snapshot["field_case_index"], fixed)
        & (snapshot["field_cycle"] == 3)
        & (snapshot["field_stage"] == 4)
    )
    result = {}
    for material, label in (("recA", "parameter_1"), ("recAS", "parameter_2")):
        use = np.asarray([
            field_mask[index] and _material(str(snapshot["case_ids"][case_index])) == material
            for index, case_index in enumerate(snapshot["field_case_index"])
        ])
        if not use.any():
            raise ValueError(f"Missing c3s4 test case for {label}")
        result[label] = {
            "sma_K": float(np.sqrt(np.mean(np.square(
                prediction["field"][use, 0] - snapshot["field_truth"][use, 0])))),
            "htf_K": float(np.sqrt(np.mean(np.square(
                prediction["field"][use, 1] - snapshot["field_truth"][use, 1])))),
            "case_count": int(use.sum()),
        }
    return result


def _aggregate(rows: list[dict]) -> dict:
    def aggregate_cohort(run_name: str, cohort_name: str) -> dict:
        result = {}
        for category in ("state", "field"):
            result[category] = {}
            for key, metrics in rows[0][run_name][cohort_name][category].items():
                result[category][key] = {"case_count": int(metrics["case_count"])}
                for metric in metrics:
                    if metric == "case_count":
                        continue
                    values = [row[run_name][cohort_name][category][key][metric] for row in rows]
                    result[category][key][metric] = {
                        "mean": float(np.mean(values)),
                        "sd": float(np.std(values, ddof=1)),
                        "seeds": list(SEEDS),
                        "values": [float(value) for value in values],
                    }
        return result

    result = {}
    for run_name in ("shared_baseline", "joint_readout"):
        result[run_name] = {
            "all_test": aggregate_cohort(run_name, "all_test"),
            "fixed_three_cycle": aggregate_cohort(run_name, "fixed_three_cycle"),
            "c3s4_by_parameter": {
                label: {
                    metric: {
                        "mean": float(np.mean([row[run_name]["c3s4_by_parameter"][label][metric] for row in rows])),
                        "sd": float(np.std([row[run_name]["c3s4_by_parameter"][label][metric] for row in rows], ddof=1)),
                        "seeds": list(SEEDS),
                        "values": [row[run_name]["c3s4_by_parameter"][label][metric] for row in rows],
                    }
                    for metric in ("sma_K", "htf_K")
                }
                for label in ("parameter_1", "parameter_2")
            },
        }
    return result


def _comparison(aggregate: dict) -> dict:
    result = {}
    for label in ("parameter_1", "parameter_2"):
        result[label] = {}
        for metric in ("sma_K", "htf_K"):
            baseline = aggregate["shared_baseline"]["c3s4_by_parameter"][label][metric]
            joint = aggregate["joint_readout"]["c3s4_by_parameter"][label][metric]
            result[label][metric] = {
                "baseline_mean": baseline["mean"],
                "joint_mean": joint["mean"],
                "absolute_change": joint["mean"] - baseline["mean"],
                "relative_change": joint["mean"] / baseline["mean"] - 1.0,
                "baseline_values": baseline["values"],
                "joint_values": joint["values"],
            }
    return result


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new joint three-cycle audit directory")
    snapshot, provenance = data()
    fixed = np.flatnonzero((snapshot["split"] == "test") & (snapshot["cycles"] == 3))
    if len(fixed) != 2:
        raise ValueError("Historical three-cycle cohort changed")
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_joint_readout_three_cycle_audit",
        "experiment": "hro_parameter_joint_three_cycle_audit_20261130_r1",
        "runs": {"shared_baseline": BASELINE_ROOT.relative_to(ROOT).as_posix(),
                 "joint_readout": JOINT_ROOT.relative_to(ROOT).as_posix()},
        "seeds": list(SEEDS),
        "three_cycle_case_ids": snapshot["case_ids"][fixed].tolist(),
        "test_case_count": int(np.count_nonzero(snapshot["split"] == "test")),
        "selection_recomputed": False,
        "candidate_promoted": False,
        "data_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "data_provenance_sha256": provenance["snapshot_sha256"],
        "source_checkpoint_sha256": {
            run_name: {str(seed): sha(root / f"s{seed}/model.pt") for seed in SEEDS}
            for run_name, root in (("shared_baseline", BASELINE_ROOT), ("joint_readout", JOINT_ROOT))
        },
        "source_code_sha256": {"examples/audit_parameter_joint_three_cycle.py": sha(Path(__file__))},
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    write(output / "protocol.json", protocol)
    rows = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            row = {"seed": seed}
            for run_name, root in (("shared_baseline", BASELINE_ROOT), ("joint_readout", JOINT_ROOT)):
                model = HierarchicalStateOperator.load(root / f"s{seed}/model.pt")
                prediction = _infer(model, snapshot)
                row[run_name] = {
                    **cohorts(prediction, snapshot),
                    "c3s4_by_parameter": _c3s4_by_parameter(prediction, snapshot),
                }
            rows.append(row)
    aggregate = _aggregate(rows)
    comparison = _comparison(aggregate)
    artifacts = {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.iterdir())
        if path.is_file()
    }
    summary = {
        "status": "completed_parameter_joint_three_cycle_audit",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": True,
        "selection_recomputed": False,
        "candidate_promoted": False,
        "per_seed": rows,
        "aggregate": aggregate,
        "comparison_joint_vs_shared_baseline": comparison,
        "artifacts": artifacts,
    }
    write(output / "summary.json", summary)
    return {"status": summary["status"], "three_cycle_cases": int(len(fixed)),
            "fresh_training_calls": 0, "fresh_solver_calls": 0}


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    snapshot, provenance = data()
    if sha(ROOT / "data/historical12_state.npz") != protocol["data_snapshot_sha256"]:
        raise ValueError("Historical snapshot changed")
    if provenance["snapshot_sha256"] != protocol["data_provenance_sha256"]:
        raise ValueError("Data provenance changed")
    if sha(Path(__file__)) != protocol["source_code_sha256"]["examples/audit_parameter_joint_three_cycle.py"]:
        raise ValueError("Audit source code changed")
    for run_name, root_text in protocol["runs"].items():
        root = ROOT / root_text
        for seed in protocol["seeds"]:
            checkpoint = root / f"s{seed}/model.pt"
            expected = protocol["source_checkpoint_sha256"][run_name][str(seed)]
            if sha(checkpoint) != expected:
                raise ValueError(f"Source checkpoint changed: {run_name}/s{seed}")
    rows = []
    with threadpool_limits(limits=1):
        for seed in protocol["seeds"]:
            row = {"seed": int(seed)}
            for run_name, root_text in protocol["runs"].items():
                root = ROOT / root_text
                model = HierarchicalStateOperator.load(root / f"s{seed}/model.pt")
                prediction = _infer(model, snapshot)
                row[run_name] = {
                    **cohorts(prediction, snapshot),
                    "c3s4_by_parameter": _c3s4_by_parameter(prediction, snapshot),
                }
            rows.append(row)
    aggregate = _aggregate(rows)
    comparison = _comparison(aggregate)
    if aggregate != summary["aggregate"] or comparison != summary["comparison_joint_vs_shared_baseline"]:
        raise ValueError("Joint three-cycle replay mismatch")
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    return {"status": "verified_parameter_joint_three_cycle_audit", "checkpoints_replayed": 6,
            "fresh_training_calls": 0, "fresh_solver_calls": 0, "sealed_test_cases_opened": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Compare ordinary and composite HRO continuation on the held-out third cycle.

This audit reuses the sealed historical predictions produced by the ordinary
continuation and the selected composite checkpoint.  It does not fit a model,
open a new cohort, or call the physical solver.  The public-facing labels are
Parameter 1 and Parameter 2; raw case identifiers remain only in the evidence
manifest for traceability.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, data, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_third_cycle_continuation_20261203_r2"
SEEDS = (20261121, 20261122, 20261123)
RUNS = {
    "ordinary_continuation": ROOT
    / "evidence/local_studies/hro_composite_postselection_three_cycle_20261127_r1/ordinary_continuation",
    "selected_composite": ROOT
    / "evidence/local_studies/hro_composite_postselection_three_cycle_20261127_r1/selected_composite",
}
TIME_BINS = {
    "entry": (0.0, 0.0),
    "early": (1.0 / 49.0, 0.20),
    "mid": (0.20, 0.60),
    "late": (0.60, 1.0),
}
RADIAL_BINS = {
    "center": (0.0, 1.0 / 3.0),
    "middle": (1.0 / 3.0, 2.0 / 3.0),
    "outer": (2.0 / 3.0, 1.0),
}


def _mask(values: np.ndarray, bounds: tuple[float, float], *, closed: bool = False) -> np.ndarray:
    lo, hi = bounds
    if lo == hi:
        return np.isclose(values, lo)
    return (values >= lo) & (values <= hi if closed else values < hi)


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _parameter_label(case_id: str) -> str:
    return "Parameter 2" if "_recas_" in case_id.lower() else "Parameter 1"


def _load_predictions(root: Path, seed: int) -> np.ndarray:
    path = root / f"s{seed}" / "test_predictions.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        if "field" not in archive.files:
            raise ValueError(f"Missing field prediction in {path}")
        return np.asarray(archive["field"], dtype=np.float64)


def _test_rows(snapshot: dict) -> list[dict]:
    test_cases = np.flatnonzero(snapshot["split"] == "test")
    field_rows = np.flatnonzero(
        np.isin(snapshot["field_case_index"], test_cases) & (snapshot["field_cycle"] == 3)
    )
    rows = []
    for index in field_rows:
        case_index = int(snapshot["field_case_index"][index])
        case_id = str(snapshot["case_ids"][case_index])
        rows.append(
            {
                "field_row": int(index),
                "case_index": case_index,
                "case_id": case_id,
                "parameter": _parameter_label(case_id),
                "cycle": int(snapshot["field_cycle"][index]),
                "stage": int(snapshot["field_stage"][index]),
            }
        )
    expected = {(row["parameter"], row["stage"]) for row in rows}
    if len(rows) != 4 or expected != {
        ("Parameter 1", 2),
        ("Parameter 1", 4),
        ("Parameter 2", 2),
        ("Parameter 2", 4),
    }:
        raise ValueError(f"Unexpected third-cycle field rows: {rows}")
    return rows


def _records(snapshot: dict, truth: np.ndarray, rows: list[dict], predictions: dict) -> list[dict]:
    times = np.linspace(0.0, 1.0, truth.shape[2])
    positions = np.linspace(0.0, 1.0, truth.shape[3])
    output = []
    row_mask_by_stage_parameter = {
        (row["parameter"], row["stage"]): np.asarray(
            [candidate["parameter"] == row["parameter"] and candidate["stage"] == row["stage"] for candidate in rows],
            dtype=bool,
        )
        for row in rows
    }
    for run_name, seed_map in predictions.items():
        for seed, predicted in seed_map.items():
            if predicted.shape != truth.shape:
                raise ValueError(f"Shape mismatch for {run_name}/s{seed}: {predicted.shape} vs {truth.shape}")
            error = predicted - truth
            for row in rows:
                row_mask = row_mask_by_stage_parameter[(row["parameter"], row["stage"])]
                for channel, channel_name in enumerate(("SMA", "HTF")):
                    for time_name, time_bounds in TIME_BINS.items():
                        time_mask = _mask(times, time_bounds, closed=time_name in {"entry", "late"})
                        for radial_name, radial_bounds in RADIAL_BINS.items():
                            radial_mask = _mask(positions, radial_bounds, closed=radial_name == "outer")
                            values = error[row_mask, channel][:, time_mask][:, :, radial_mask]
                            output.append(
                                {
                                    "run": run_name,
                                    "seed": int(seed),
                                    "parameter": row["parameter"],
                                    "case_id": row["case_id"],
                                    "cycle": row["cycle"],
                                    "stage": row["stage"],
                                    "channel": channel_name,
                                    "time_window": time_name,
                                    "radial_window": radial_name,
                                    "rmse_K": _rmse(values),
                                    "sample_count": int(values.size),
                                }
                            )
    return output


def _aggregate(records: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[float]] = {}
    for record in records:
        key = tuple(
            record[name]
            for name in (
                "run",
                "parameter",
                "case_id",
                "cycle",
                "stage",
                "channel",
                "time_window",
                "radial_window",
            )
        )
        grouped.setdefault(key, []).append(record["rmse_K"])
    rows = []
    for key, values in sorted(grouped.items()):
        (
            run,
            parameter,
            case_id,
            cycle,
            stage,
            channel,
            time_window,
            radial_window,
        ) = key
        rows.append(
            {
                "run": run,
                "parameter": parameter,
                "case_id": case_id,
                "cycle": int(cycle),
                "stage": int(stage),
                "channel": channel,
                "time_window": time_window,
                "radial_window": radial_window,
                "rmse_mean_K": float(np.mean(values)),
                "rmse_sd_K": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "seed_values_K": [float(value) for value in values],
                "seed_count": len(values),
            }
        )
    return rows


def _changes(aggregate: list[dict]) -> list[dict]:
    lookup = {
        tuple(
            row[name]
            for name in (
                "run",
                "parameter",
                "case_id",
                "cycle",
                "stage",
                "channel",
                "time_window",
                "radial_window",
            )
        ): row
        for row in aggregate
    }
    keys = sorted(
        {
            key[1:]
            for key in lookup
            if key[0] == "ordinary_continuation"
        }
    )
    changes = []
    for key in keys:
        ordinary = lookup[("ordinary_continuation",) + key]
        composite = lookup[("selected_composite",) + key]
        baseline = ordinary["rmse_mean_K"]
        delta = composite["rmse_mean_K"] - baseline
        changes.append(
            {
                "parameter": key[0],
                "case_id": key[1],
                "cycle": int(key[2]),
                "stage": int(key[3]),
                "channel": key[4],
                "time_window": key[5],
                "radial_window": key[6],
                "ordinary_rmse_K": baseline,
                "composite_rmse_K": composite["rmse_mean_K"],
                "absolute_change_K": delta,
                "relative_change": delta / baseline if baseline else None,
                "ordinary_seed_values_K": ordinary["seed_values_K"],
                "composite_seed_values_K": composite["seed_values_K"],
            }
        )
    return changes


def _headline_changes(changes: list[dict], *, reverse: bool) -> list[dict]:
    return sorted(
        changes,
        key=lambda row: row["relative_change"] if row["relative_change"] is not None else 0.0,
        reverse=reverse,
    )[:8]


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                    for key, value in row.items()
                }
            )


def _write_report(path: Path, summary: dict) -> None:
    overall = summary["overall_third_cycle"]
    p1 = summary["parameter_summary"]["Parameter 1"]
    p2 = summary["parameter_summary"]["Parameter 2"]
    lines = [
        "# HRO third-cycle continuation comparison / HRO 第三循环续接对照",
        "",
        "This report replays saved historical predictions for the ordinary continuation and the selected composite checkpoint. It does not train a model, call the physical solver, or change the sealed test cohort.",
        "",
        "本报告重放普通续接与复合检查点的历史保存预测，不训练模型、不调用物理求解器，也不改变封存测试队列。",
        "",
        "## Result / 结果",
        "",
        f"Across the four third-cycle field rows and both channels, the arithmetic mean of the non-entry time-radius RMSE windows changes from **{overall['ordinary_future_window_rmse_mean_K']:.4f} K** to **{overall['composite_future_window_rmse_mean_K']:.4f} K** ({overall['relative_change']:+.2%}). This is a descriptive replay result; it is not a promotion decision.",
        "",
        f"四个第三循环场记录、两个通道合并后，非入口时间—径向窗口 RMSE 的算术均值从 **{overall['ordinary_future_window_rmse_mean_K']:.4f} K** 变为 **{overall['composite_future_window_rmse_mean_K']:.4f} K**（{overall['relative_change']:+.2%}）。这是描述性回放结果，不构成模型晋级决定。",
        "",
        "| Parameter group / 参数组 | Ordinary mean non-entry window RMSE (K) | Composite mean non-entry window RMSE (K) | Change / 变化 |",
        "|---|---:|---:|---:|",
        f"| Parameter 1 | {p1['ordinary_future_window_rmse_mean_K']:.4f} | {p1['composite_future_window_rmse_mean_K']:.4f} | {p1['relative_change']:+.2%} |",
        f"| Parameter 2 | {p2['ordinary_future_window_rmse_mean_K']:.4f} | {p2['composite_future_window_rmse_mean_K']:.4f} | {p2['relative_change']:+.2%} |",
        "",
        "## Interpretation / 解释",
        "",
        "- Parameter 2 carries the clear late-time SMA benefit, concentrated in the middle radial region.",
        "- Parameter 1 has the largest localized regression in late SMA at the middle radius, with a smaller late HTF regression near the center.",
        "- The composite checkpoint therefore remains a targeted research continuation, not a universal replacement for the protected-state reference.",
        "",
        "- Parameter 2 的明显收益集中在 SMA 后段和中间径向区域。",
        "- Parameter 1 最大的局部退步位于 SMA 后段中间径向区域，中心侧 HTF 后段也有较小退步。",
        "- 因此复合检查点继续作为有针对性的研究续接方案，不替换状态保护参考作为通用默认方案。",
        "",
        "## Evidence / 证据",
        "",
        "The machine-readable comparison is in `summary.json` and `third_cycle_comparison.csv`. The headline metric is an arithmetic mean over non-entry time-radius windows, so the detailed table remains the authoritative spatial and temporal view. The source predictions are the three saved seeds for each run. Exact replay is checked by the companion command:",
        "",
        "机器可读对照见 `summary.json` 和 `third_cycle_comparison.csv`。摘要指标是非入口时间—径向窗口的算术均值，详细表格仍是空间和时间差异的权威视图。源预测为两种方案各自保存的三个种子。可用以下命令执行精确回放核验：",
        "",
        "```powershell",
        "python -m examples.audit_hro_third_cycle_continuation --output evidence/local_studies/hro_third_cycle_continuation_20261203_r2 --verify-only",
        "```",
        "",
        "No physical-solver calls or fresh training calls were made. Independent material/grid coverage, energy closure and independent long-horizon truth remain open.",
        "",
        "本轮没有物理求解器调用或新增训练。独立材料/网格覆盖、能量闭合和独立长时真值仍未完成。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _summary(snapshot: dict, provenance: dict, rows: list[dict], aggregate: list[dict], changes: list[dict], output: Path) -> dict:
    future = [row for row in changes if row["time_window"] != "entry"]

    def mean_for(subset: list[dict], field: str) -> float:
        return float(np.mean([row[field] for row in subset]))

    overall = {
        "ordinary_future_window_rmse_mean_K": mean_for(future, "ordinary_rmse_K"),
        "composite_future_window_rmse_mean_K": mean_for(future, "composite_rmse_K"),
        "absolute_change_K": mean_for(future, "absolute_change_K"),
        "relative_change": mean_for(future, "absolute_change_K") / mean_for(future, "ordinary_rmse_K"),
        "comparison_count": len(future),
    }
    parameter_summary = {}
    for parameter in ("Parameter 1", "Parameter 2"):
        subset = [row for row in future if row["parameter"] == parameter]
        baseline = mean_for(subset, "ordinary_rmse_K")
        candidate = mean_for(subset, "composite_rmse_K")
        parameter_summary[parameter] = {
            "ordinary_future_window_rmse_mean_K": baseline,
            "composite_future_window_rmse_mean_K": candidate,
            "absolute_change_K": candidate - baseline,
            "relative_change": (candidate - baseline) / baseline,
            "comparison_count": len(subset),
        }
    return {
        "status": "completed_hro_third_cycle_continuation_comparison",
        "experiment": "hro_third_cycle_continuation_20261203_r2",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "historical_replay_only": True,
        "test_case_count": int(np.count_nonzero(snapshot["split"] == "test")),
        "third_cycle_field_row_count": len(rows),
        "third_cycle_case_ids": [row["case_id"] for row in rows[::2]],
        "data_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "data_provenance_sha256": provenance["snapshot_sha256"],
        "source_prediction_sha256": {
            run_name: {str(seed): sha(root / f"s{seed}" / "test_predictions.npz") for seed in SEEDS}
            for run_name, root in RUNS.items()
        },
        "source_code_sha256": {
            "examples/audit_hro_third_cycle_continuation.py": sha(Path(__file__)),
            "examples/multicycle_multistep.py": sha(ROOT / "examples/multicycle_multistep.py"),
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "overall_third_cycle": overall,
        "parameter_summary": parameter_summary,
        "largest_regressions": _headline_changes(future, reverse=True),
        "largest_improvements": _headline_changes(future, reverse=False),
        "aggregate": aggregate,
        "changes": changes,
        "artifacts": {},
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new third-cycle comparison directory")
    snapshot, provenance = data()
    rows = _test_rows(snapshot)
    field_indices = np.asarray([row["field_row"] for row in rows], dtype=int)
    truth = snapshot["field_truth"][field_indices]
    predictions = {
        run_name: {seed: _load_predictions(root, seed)[field_indices] for seed in SEEDS}
        for run_name, root in RUNS.items()
    }
    output.mkdir(parents=True)
    protocol = {
        "status": "written_before_hro_third_cycle_continuation_comparison",
        "experiment": "hro_third_cycle_continuation_20261203_r2",
        "runs": {name: path.relative_to(ROOT).as_posix() for name, path in RUNS.items()},
        "seeds": list(SEEDS),
        "sealed_test_case_count": int(np.count_nonzero(snapshot["split"] == "test")),
        "third_cycle_field_row_count": len(rows),
        "third_cycle_case_ids": [row["case_id"] for row in rows[::2]],
        "data_snapshot_sha256": sha(ROOT / "data/historical12_state.npz"),
        "data_provenance_sha256": provenance["snapshot_sha256"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation_limit": "Historical saved-prediction comparison; no checkpoint promotion or independent generalization claim.",
    }
    write(output / "protocol.json", protocol)
    started = time.perf_counter()
    records = _records(snapshot, truth, rows, predictions)
    aggregate = _aggregate(records)
    changes = _changes(aggregate)
    summary = _summary(snapshot, provenance, rows, aggregate, changes, output)
    summary["total_seconds"] = float(time.perf_counter() - started)
    _write_csv(output / "third_cycle_comparison.csv", changes)
    summary["artifacts"] = {
        path.relative_to(output).as_posix(): sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "summary.json"
    }
    write(output / "summary.json", summary)
    _write_report(ROOT / "docs/HRO_THIRD_CYCLE_CONTINUATION_COMPARISON_20261203.md", summary)
    return {
        "status": summary["status"],
        "third_cycle_field_rows": len(rows),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "overall_relative_change": summary["overall_third_cycle"]["relative_change"],
        "parameter_summary": summary["parameter_summary"],
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    snapshot, provenance = data()
    if sha(ROOT / "data/historical12_state.npz") != protocol["data_snapshot_sha256"]:
        raise ValueError("Historical snapshot changed")
    if provenance["snapshot_sha256"] != protocol["data_provenance_sha256"]:
        raise ValueError("Data provenance changed")
    rows = _test_rows(snapshot)
    field_indices = np.asarray([row["field_row"] for row in rows], dtype=int)
    truth = snapshot["field_truth"][field_indices]
    predictions = {
        run_name: {seed: _load_predictions(root, seed)[field_indices] for seed in protocol["seeds"]}
        for run_name, root in RUNS.items()
    }
    records = _records(snapshot, truth, rows, predictions)
    aggregate = _aggregate(records)
    changes = _changes(aggregate)
    replay = _summary(snapshot, provenance, rows, aggregate, changes, output)
    replay["total_seconds"] = summary["total_seconds"]
    replay["artifacts"] = summary["artifacts"]
    for key in ("status", "overall_third_cycle", "parameter_summary", "largest_regressions", "largest_improvements", "aggregate", "changes"):
        if replay[key] != summary[key]:
            raise ValueError(f"Comparison replay mismatch: {key}")
    for relative, expected in summary["artifacts"].items():
        if sha(output / relative) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    return {
        "status": "verified_hro_third_cycle_continuation_comparison",
        "third_cycle_field_rows": len(rows),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))

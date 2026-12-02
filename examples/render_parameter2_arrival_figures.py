"""Re-render archived Parameter 2 arrival diagnostics with presentation labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "weighted": {
        "source": ROOT / "evidence/local_studies/loading_phase_weighted_20261121/arrival_diagnostics.csv",
        "candidate_column": "weighted_arrival_ms",
        "candidate_missed_column": "weighted_missed",
        "candidate_title": "Near-saturation weighted readout",
        "figure_name": "parameter2_weighted_arrival.png",
        "title": "Parameter 2 loading | near-saturation weighting at the 0.9 phase threshold",
        "reduction": "Error reduction: selected − weighted",
    },
    "central": {
        "source": ROOT / "evidence/local_studies/loading_phase_central_20261121/arrival_diagnostics.csv",
        "candidate_column": "central_arrival_ms",
        "candidate_missed_column": "central_missed",
        "candidate_title": "Central-radial correction",
        "figure_name": "parameter2_central_arrival.png",
        "title": "Parameter 2 loading | central-radial correction at the 0.9 phase threshold",
        "reduction": "Error reduction: selected − central",
    },
}
RADIAL_NODES = 101


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def optional_float(value: str) -> float:
    if value is None or value.strip() == "":
        return float("nan")
    number = float(value)
    return number if np.isfinite(number) else float("nan")


def as_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Expected a Boolean CSV value, got {value!r}")
    return normalized == "true"


def load_test_diagnostics(source: Path, candidate_column: str,
                          candidate_missed_column: str) -> dict[str, Any]:
    required = {
        "split", "case_id", "radius_mm", "thickness_um", "peak_pressure_MPa",
        "radial_node", "reference_arrival_ms", "baseline_arrival_ms",
        candidate_column, "baseline_missed", candidate_missed_column,
    }
    cases: OrderedDict[str, dict[str, Any]] = OrderedDict()
    row_count = 0
    unreachable_reference_nodes = 0
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {source.name}: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            if row["split"] != "test":
                continue
            row_count += 1
            case_id = row["case_id"]
            if case_id not in cases:
                cases[case_id] = {
                    "radius_mm": float(row["radius_mm"]),
                    "thickness_um": float(row["thickness_um"]),
                    "peak_pressure_MPa": float(row["peak_pressure_MPa"]),
                    "reference": np.full(RADIAL_NODES, np.nan),
                    "baseline_error": np.full(RADIAL_NODES, np.nan),
                    "candidate_error": np.full(RADIAL_NODES, np.nan),
                    "baseline_missed": np.zeros(RADIAL_NODES, dtype=bool),
                    "candidate_missed": np.zeros(RADIAL_NODES, dtype=bool),
                    "seen": np.zeros(RADIAL_NODES, dtype=bool),
                }
            case = cases[case_id]
            node = int(row["radial_node"])
            if not 0 <= node < RADIAL_NODES or case["seen"][node]:
                raise ValueError(f"Invalid or duplicate radial node {node} in {source.name}")
            case["seen"][node] = True
            expected = optional_float(row["reference_arrival_ms"])
            baseline = optional_float(row["baseline_arrival_ms"])
            candidate = optional_float(row[candidate_column])
            if not np.isfinite(expected):
                # The archived plot masks locations where the reference never
                # reaches the threshold, even if a prediction crosses it.
                unreachable_reference_nodes += 1
                continue
            baseline_missed = as_bool(row["baseline_missed"])
            candidate_missed = as_bool(row[candidate_missed_column])
            if baseline_missed == np.isfinite(baseline) or candidate_missed == np.isfinite(candidate):
                raise ValueError("Archived miss flags disagree with arrival values")
            case["reference"][node] = expected
            case["baseline_missed"][node] = baseline_missed
            case["candidate_missed"][node] = candidate_missed
            if np.isfinite(baseline):
                case["baseline_error"][node] = abs(baseline - expected)
            if np.isfinite(candidate):
                case["candidate_error"][node] = abs(candidate - expected)

    if row_count == 0 or not cases:
        raise ValueError(f"No test diagnostics found in {source}")
    improvement = []
    for case in cases.values():
        common = np.isfinite(case["baseline_error"]) & np.isfinite(case["candidate_error"])
        values = np.full(RADIAL_NODES, np.nan)
        values[common] = case["baseline_error"][common] - case["candidate_error"][common]
        improvement.append(values)
    return {
        "cases": list(cases.values()),
        "row_count": row_count,
        "condition_count": len(cases),
        "unreachable_reference_nodes": unreachable_reference_nodes,
        "baseline_error": np.stack([case["baseline_error"] for case in cases.values()]),
        "candidate_error": np.stack([case["candidate_error"] for case in cases.values()]),
        "baseline_missed": np.stack([case["baseline_missed"] for case in cases.values()]),
        "candidate_missed": np.stack([case["candidate_missed"] for case in cases.values()]),
        "improvement": np.stack(improvement),
    }


def render_figure(path: Path, config: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    cases = diagnostics["cases"]
    base_error = diagnostics["baseline_error"]
    candidate_error = diagnostics["candidate_error"]
    improvement = diagnostics["improvement"]
    vmax = max(float(np.nanmax(base_error)), float(np.nanmax(candidate_error)), 1e-9)
    gain = max(float(np.nanmax(np.abs(improvement))), 1e-9)
    radius = np.linspace(0.0, 1.0, RADIAL_NODES)
    labels = [f"Case {index + 1} · R{case['radius_mm']:.0f} · P{case['peak_pressure_MPa']:.3f}"
              for index, case in enumerate(cases)]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.3), layout="constrained")
    fig.suptitle(config["title"], fontsize=15)
    for ax, values, title, misses in (
        (axes[0], base_error, "Selected saturation readout", diagnostics["baseline_missed"]),
        (axes[1], candidate_error, config["candidate_title"], diagnostics["candidate_missed"]),
    ):
        image = ax.imshow(values, origin="lower", aspect="auto", interpolation="nearest",
                          extent=(radius[0], radius[-1], -0.5, len(cases) - 0.5),
                          cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Normalized radius r/R")
        ax.set_yticks(np.arange(len(cases)), labels if ax is axes[0] else [])
        ax.set_ylabel("Test case" if ax is axes[0] else "")
        case_indices, radial_indices = np.nonzero(misses)
        ax.scatter(radius[radial_indices], case_indices, marker="x", color="#5be7ff",
                   s=24, linewidths=1.4, label="reference reached, prediction missed")
        if len(case_indices):
            ax.legend(loc="upper left", fontsize=7.2, framealpha=0.9)
        fig.colorbar(image, ax=ax, label="Absolute arrival error (ms)")

    image = axes[2].imshow(improvement, origin="lower", aspect="auto", interpolation="nearest",
                           extent=(radius[0], radius[-1], -0.5, len(cases) - 0.5),
                           cmap="RdBu", vmin=-gain, vmax=gain)
    axes[2].set_title(config["reduction"])
    axes[2].set_xlabel("Normalized radius r/R")
    axes[2].set_yticks(np.arange(len(cases)), [])
    axes[2].set_ylabel("")
    case_indices, radial_indices = np.nonzero(diagnostics["candidate_missed"])
    axes[2].scatter(radius[radial_indices], case_indices, marker="x", color="#151515",
                    s=24, linewidths=1.4, label="corrected prediction missed")
    if len(case_indices):
        axes[2].legend(loc="upper left", fontsize=7.2, framealpha=0.9)
    fig.colorbar(image, ax=axes[2], label="Reduction in error (ms)")
    for ax in axes:
        ax.set_ylim(-0.5, len(cases) - 0.5)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="evidence/local_studies/parameter_group_figure_label_refresh_20261201_r1",
        help="New evidence directory for the display-only figure refresh.",
    )
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    evidence_root = (ROOT / "evidence/local_studies").resolve()
    if not output.is_relative_to(evidence_root) or output == evidence_root:
        raise ValueError("Output must be a new directory below evidence/local_studies")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    loaded = {}
    for name, config in STUDIES.items():
        loaded[name] = load_test_diagnostics(
            config["source"], config["candidate_column"], config["candidate_missed_column"]
        )
    output.mkdir()
    protocol = {
        "status": "prepared_parameter_label_figure_refresh",
        "purpose": "Replace internal group names in two report-facing loading figures with Parameter 2.",
        "display_label": "Parameter 2",
        "data_policy": {
            "reuse_existing_arrival_diagnostic_csv": True,
            "new_model_inference": False,
            "new_model_training_calls": 0,
            "fresh_physical_solver_calls": 0,
            "new_test_evaluation_or_selection": False,
        },
        "source_studies": {
            name: {
                "csv": config["source"].relative_to(ROOT).as_posix(),
                "sha256": sha256(config["source"]),
                "test_rows": loaded[name]["row_count"],
                "test_conditions": loaded[name]["condition_count"],
                "unreachable_reference_nodes": loaded[name]["unreachable_reference_nodes"],
            }
            for name, config in STUDIES.items()
        },
        "output_files": {name: config["figure_name"] for name, config in STUDIES.items()},
        "limitations": [
            "The figures visualize previously exported test-split arrival diagnostics.",
            "This refresh changes display labels and layout only; it does not add validation evidence.",
        ],
    }
    protocol_path = output / "protocol.json"
    write_json(protocol_path, protocol)

    figure_hashes = {}
    for name, config in STUDIES.items():
        figure_path = output / config["figure_name"]
        render_figure(figure_path, config, loaded[name])
        figure_hashes[config["figure_name"]] = sha256(figure_path)

    summary = {
        "status": "completed_parameter_label_figure_refresh",
        "interpretation_scope": "Display-only refresh of archived diagnostics; no model comparison or promotion.",
        "display_label": "Parameter 2",
        "source_studies": protocol["source_studies"],
        "figures": figure_hashes,
        "reused_test_rows": {name: value["row_count"] for name, value in loaded.items()},
        "reused_test_conditions": {name: value["condition_count"] for name, value in loaded.items()},
        "unreachable_reference_nodes": {name: value["unreachable_reference_nodes"] for name, value in loaded.items()},
        "new_model_inference_calls": 0,
        "new_model_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "new_test_evaluation_or_selection": False,
    }
    summary_path = output / "summary.json"
    write_json(summary_path, summary)
    verification = {
        "status": "verified_parameter_label_figure_refresh",
        "protocol_sha256": sha256(protocol_path),
        "summary_sha256": sha256(summary_path),
        "script_sha256": sha256(Path(__file__).resolve()),
        "source_csv_sha256": {name: sha256(config["source"]) for name, config in STUDIES.items()},
        "figure_sha256": figure_hashes,
        "reused_test_rows": summary["reused_test_rows"],
        "reused_test_conditions": summary["reused_test_conditions"],
        "new_model_inference_calls": 0,
        "new_model_training_calls": 0,
        "fresh_physical_solver_calls": 0,
        "new_test_evaluation_or_selection": False,
    }
    write_json(output / "verification.json", verification)
    print(json.dumps(verification, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

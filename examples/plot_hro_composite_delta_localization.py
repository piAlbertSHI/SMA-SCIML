"""Render the archived third-cycle HRO delta-localization figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "evidence/local_studies/hro_composite_candidate_delta_20261127_r1/analysis.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_composite_candidate_delta_20261127_r1/delta_localization.png"
CASES = ("c3s2", "c3s4")
MATERIALS = (("recA", "#D55E00"), ("recAS", "#0072B2"))


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def render(input_path: Path = DEFAULT_INPUT, output_path: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    analysis = _load(input_path)
    aggregate = analysis["aggregate"]
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=220)
    figure.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.14, wspace=0.20, hspace=0.34)
    for row, case in enumerate(CASES):
        time_axis = axes[row, 0]
        radius_axis = axes[row, 1]
        for material, color in MATERIALS:
            profile = aggregate[f"{case}_{material}"]["channels"]["SMA"]
            time_profile = profile["time"]
            radius_profile = profile["position"]
            time_axis.plot(
                np.asarray(time_profile["times"], dtype=float),
                np.asarray(time_profile["delta_K"], dtype=float),
                color=color,
                linewidth=2.0,
                label=material,
            )
            radius_axis.plot(
                np.asarray(radius_profile["positions"], dtype=float),
                np.asarray(radius_profile["delta_K"], dtype=float),
                color=color,
                linewidth=2.0,
                label=material,
            )
        for axis in (time_axis, radius_axis):
            axis.axhline(0.0, color="#404040", linewidth=0.9, zorder=0)
            axis.grid(axis="y", color="#D9E1E8", linewidth=0.7, alpha=0.8)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.tick_params(colors="#303840")
            axis.set_ylabel("Δ RMSE (K)")
        time_axis.axvline(0.9, color="#8A8F98", linewidth=1.0, linestyle="--")
        radius_axis.axvspan(0.25, 0.80, color="#EAF3F6", alpha=0.8, zorder=0)
        time_axis.set_xlim(0.0, 1.0)
        radius_axis.set_xlim(0.0, 1.0)
        time_axis.set_title(f"{case.upper()} · temporal profile", loc="left", fontweight="bold")
        radius_axis.set_title(f"{case.upper()} · radial profile", loc="left", fontweight="bold")
        if row == 1:
            time_axis.set_xlabel("Normalized time")
            radius_axis.set_xlabel("Normalized radius")
        if row == 0:
            time_axis.legend(frameon=False, ncol=2, loc="best")

    figure.suptitle(
        "Composite HRO continuation · third-cycle SMA error localization",
        fontsize=15,
        fontweight="bold",
        color="#17212B",
    )
    figure.text(
        0.5,
        0.01,
        "Candidate minus ordinary continuation. Negative values indicate lower RMSE. "
        "The shaded radial interval is the prepared terminal-SMA screen window.",
        ha="center",
        fontsize=9.5,
        color="#4A5560",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return {
        "status": "rendered_hro_composite_delta_localization",
        "input": str(Path(input_path).relative_to(ROOT)).replace("\\", "/"),
        "output": str(output_path.relative_to(ROOT)).replace("\\", "/"),
        "cases": list(CASES),
        "materials": [material for material, _ in MATERIALS],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(render(args.input, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

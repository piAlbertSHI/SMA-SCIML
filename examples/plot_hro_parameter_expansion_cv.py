"""Plot condition-level HTF error changes using public Parameter labels only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .multicycle_multistep import ROOT


DEFAULT_STUDY = ROOT / "evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1"
DEFAULT_FIGURE = "figures/parameter_group_condition_cv.png"
PARAMETERS = ("Parameter 1", "Parameter 2")
METRICS = (("late_htf_K", "Late-stage HTF"), ("future_htf_K", "Full-forecast HTF"))


def plot(study: Path = DEFAULT_STUDY) -> Path:
    study = Path(study).resolve()
    summary = json.loads((study / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed_corrected_parameter_expansion_cv_audit":
        raise ValueError("Expected the corrected condition-level CV audit")
    if summary["fresh_solver_calls"] != 0 or summary["fresh_training_branches"] != 0:
        raise ValueError("The figure source is not a replay-only audit")

    target = study / DEFAULT_FIGURE
    if target.exists():
        raise FileExistsError(f"Preserve existing figure: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), sharex=True)
    colors = {"improved": "#167C80", "regressed": "#C04C45"}
    for row, parameter in enumerate(PARAMETERS):
        metrics = summary["aggregate"][parameter]["metrics"]
        for column, (metric, title) in enumerate(METRICS):
            ax = axes[row, column]
            change = np.asarray(metrics[metric]["fold_relative_changes"], dtype=float) * 100.0
            if change.shape != (5,):
                raise ValueError(f"Expected five condition folds for {parameter}, {metric}")
            x = np.arange(1, 6)
            bar_colors = [colors["improved"] if value < 0 else colors["regressed"] for value in change]
            bars = ax.bar(x, change, color=bar_colors, width=0.68, edgecolor="white", linewidth=0.5)
            ax.axhline(0.0, color="#333333", linewidth=0.9)
            ax.grid(axis="y", color="#DCE2E5", linewidth=0.7, alpha=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{parameter} · {title}", loc="left", fontsize=10.5, fontweight="semibold")
            ax.set_ylabel("RMSE change (%)")
            ax.set_xticks(x, [f"{value}" for value in x])
            ax.set_xlabel("Held-out condition fold")
            extent = max(float(np.max(np.abs(change))), 1.0)
            ax.set_ylim(min(0.0, float(np.min(change)) - 0.18 * extent),
                        max(0.0, float(np.max(change)) + 0.22 * extent))
            for bar, value in zip(bars, change):
                offset = 0.035 * extent if value >= 0 else -0.045 * extent
                ax.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:+.1f}%",
                        ha="center", va="bottom" if value >= 0 else "top", fontsize=8.2,
                        color="#263238")

    fig.suptitle("Held-out condition performance of the time-gated HTF adapter",
                 x=0.07, y=0.995, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.07, 0.955,
             "Each bar pools three seed RMSE values for one condition. Positive values indicate regression.",
             ha="left", va="top", fontsize=9, color="#4B5960")
    fig.text(0.07, 0.015,
             "Leave-one-condition-out within each group · five conditions per group · archived data only",
             ha="left", fontsize=8.5, color="#4B5960")
    fig.tight_layout(rect=(0.04, 0.055, 0.99, 0.93), h_pad=1.3, w_pad=1.1)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    args = parser.parse_args()
    print(json.dumps({"status": "created_condition_level_cv_figure", "figure": str(plot(args.study))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

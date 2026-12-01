"""Create a compact dot-and-interval plot for the case-grouped WP4 screen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "evidence/local_studies/operator_case_grouped_parity_20261201_r2/summary.json"
DEFAULT_OUTPUT = ROOT / "assets/research_v1/operator_case_grouped_parity_20261201_r2.png"
MODEL_ORDER = (
    "dense_mlp",
    "fourier_feature_operator",
    "deeponet",
    "POD_Ridge",
    "FNO2D_reference",
    "persistence",
)
MODEL_LABELS = {
    "dense_mlp": "Dense field MLP",
    "fourier_feature_operator": "Fourier-feature operator",
    "deeponet": "DeepONet",
    "POD_Ridge": "POD / Ridge",
    "FNO2D_reference": "Space-time FNO",
    "persistence": "Entry persistence",
}
COLORS = {
    "dense_mlp": "#007C91",
    "fourier_feature_operator": "#D17A00",
    "deeponet": "#6B62A8",
    "POD_Ridge": "#39845B",
    "FNO2D_reference": "#A94D4D",
    "persistence": "#777777",
}
METRICS = (
    ("field_rmse_K", "Full field"),
    ("sma_rmse_K", "SMA field"),
    ("htf_rmse_K", "HTF field"),
)


def _metric(summary: dict, model: str, metric: str) -> tuple[float, float]:
    if model in ("POD_Ridge", "persistence"):
        value = summary["matched_baselines_from_reference_screen"][model]["pooled_oof_scores"][metric]
        return float(value), 0.0
    values = summary["models"][model]["pooled_oof_mean_sd_across_seeds"][metric]
    return float(values["mean"]), float(values["sd"])


def plot(summary_path: Path, output_path: Path) -> dict[str, str | int]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed_case_grouped_operator_parity":
        raise ValueError("the comparison summary is not marked complete")
    if summary.get("official_test_labels_loaded") or summary.get("fresh_solver_calls") != 0:
        raise ValueError("unexpected test-label or physical-solver use in this study")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite an existing figure: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.1), sharey=True)
    y = np.arange(len(MODEL_ORDER), dtype=float)
    for axis, (metric, title) in zip(axes, METRICS):
        for index, model in enumerate(MODEL_ORDER):
            mean, sd = _metric(summary, model, metric)
            axis.errorbar(
                mean,
                y[index],
                xerr=sd if sd > 0 else None,
                fmt="o",
                markersize=6.5,
                capsize=3 if sd > 0 else 0,
                linewidth=1.3,
                color=COLORS[model],
                zorder=3,
            )
            label_x = mean + sd + 0.06
            axis.annotate(
                f"{mean:.2f}",
                (label_x, y[index]),
                va="center",
                fontsize=8.5,
                color="#30343B",
            )
        axis.set_title(title, fontsize=11, pad=10, weight="semibold")
        axis.set_xlim(0, 6.6)
        axis.set_xticks(np.arange(0, 6.1, 1.0))
        axis.set_xlabel("Out-of-fold RMSE (K)", fontsize=9)
        axis.grid(axis="x", color="#DDE2E7", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#B9C0C8")
        axis.spines["bottom"].set_color("#B9C0C8")
        axis.tick_params(axis="both", labelsize=8.5, length=0, pad=6)
    axes[0].set_yticks(y, [MODEL_LABELS[name] for name in MODEL_ORDER])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Model", fontsize=9)
    fig.suptitle("Case-grouped field prediction comparison", x=0.5, y=0.98, fontsize=14, weight="semibold")
    fig.text(
        0.5,
        0.025,
        "Four complete-case folds; eight archived cases. Neural intervals show across-seed SD, not case-sampling uncertainty.",
        ha="center",
        fontsize=8.3,
        color="#545B64",
    )
    fig.tight_layout(rect=(0.015, 0.075, 0.995, 0.94), w_pad=1.6)
    fig.savefig(output_path, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return {
        "status": "created_case_grouped_operator_parity_figure",
        "summary": str(summary_path),
        "output": str(output_path),
        "models": len(MODEL_ORDER),
        "metrics": len(METRICS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = args.summary.resolve()
    output = args.output.resolve()
    if not summary.is_relative_to(ROOT.resolve()) or not output.is_relative_to(ROOT.resolve()):
        raise ValueError("summary and figure output must remain inside the repository workspace")
    print(json.dumps(plot(summary, output), indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

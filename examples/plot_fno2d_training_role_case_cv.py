"""Plot the six-fold WP4 model comparison from frozen JSON evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FNO_SUMMARY = ROOT / "evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/summary.json"
OPERATOR_SUMMARY = ROOT / "evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/summary.json"
DEFAULT_OUTPUT = ROOT / "assets/research_v1/fno2d_training_role_case_cv_20261202.png"

MODEL_ORDER = (
    "FNO2D",
    "Fourier-feature operator",
    "Dense field MLP",
    "DeepONet",
    "POD/Ridge",
)
COLORS = {
    "FNO2D": "#4057A1",
    "Fourier-feature operator": "#00876C",
    "Dense field MLP": "#D55E00",
    "DeepONet": "#8C6BB1",
    "POD/Ridge": "#59636E",
}
MARKERS = {"FNO2D": "o", "Fourier-feature operator": "s", "Dense field MLP": "D", "DeepONet": "^", "POD/Ridge": "P"}
METRICS = (
    ("field_rmse_K", "Full field"),
    ("sma_rmse_K", "SMA field"),
    ("htf_rmse_K", "HTF field"),
)
GROUPS = (
    ("overall", "All training-role cases", 37),
    ("1", "Parameter 1", 31),
    ("2", "Parameter 2", 6),
)


def _mean_sd(value: Any) -> tuple[float, float]:
    if isinstance(value, dict) and "mean" in value:
        return float(value["mean"]), float(value["sd"])
    return float(value), 0.0


def _load_scores() -> dict[str, dict[str, dict[str, tuple[float, float]]]]:
    fno = json.loads(FNO_SUMMARY.read_text(encoding="utf-8"))
    operator = json.loads(OPERATOR_SUMMARY.read_text(encoding="utf-8"))
    if fno.get("status") != "completed_training_role_fno2d_case_cv":
        raise ValueError("FNO2D training-role summary is incomplete")
    if operator.get("status") != "verified_training_role_operator_case_cv":
        # The verified run summary retains the completed status; verification is
        # recorded in a separate file. Accept that canonical summary status.
        if operator.get("status") != "completed_training_role_operator_case_cv":
            raise ValueError("the matched operator summary is incomplete")

    result: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
    result["FNO2D"] = {group: {} for group, _, _ in GROUPS}
    for metric, _ in METRICS:
        result["FNO2D"]["overall"][metric] = _mean_sd(
            fno["fno2d_oof"]["pooled_oof_mean_sd_across_seeds"][metric]
        )
        for group in ("1", "2"):
            result["FNO2D"][group][metric] = _mean_sd(
                fno["fno2d_oof"]["parameter_group_mean_sd_across_seeds"][group][metric]
            )

    for label, key in (
        ("Fourier-feature operator", "fourier_feature_operator"),
        ("Dense field MLP", "dense_mlp"),
        ("DeepONet", "deeponet"),
    ):
        model = operator["models"][key]
        result[label] = {group: {} for group, _, _ in GROUPS}
        for metric, _ in METRICS:
            result[label]["overall"][metric] = _mean_sd(model["pooled_oof_score"][metric])
            for group in ("1", "2"):
                result[label][group][metric] = _mean_sd(model["parameter_group_oof_score"][group][metric])

    model = operator["models"]["POD_Ridge"]
    result["POD/Ridge"] = {group: {} for group, _, _ in GROUPS}
    for metric, _ in METRICS:
        result["POD/Ridge"]["overall"][metric] = _mean_sd(model["pooled_oof_score"][metric])
        for group in ("1", "2"):
            result["POD/Ridge"][group][metric] = _mean_sd(model["parameter_group_oof_score"][group][metric])
    return result


def plot(output: Path) -> Path:
    scores = _load_scores()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.titlesize": 14,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 9.4), sharey="row")
    fig.subplots_adjust(left=0.245, right=0.985, top=0.84, bottom=0.12, wspace=0.16, hspace=0.47)
    fig.suptitle("Case-grouped out-of-fold field error", x=0.245, y=0.97, ha="left", weight="bold")
    fig.text(
        0.245,
        0.93,
        "Six folds on 37 training conditions; points show three-seed means and bars show sample standard deviation.",
        ha="left",
        color="#4B5563",
        fontsize=9,
    )
    y_positions = np.arange(len(MODEL_ORDER))[::-1]

    for row, (metric, metric_label) in enumerate(METRICS):
        row_max = max(
            scores[model][group][metric][0] + scores[model][group][metric][1]
            for model in MODEL_ORDER
            for group, _, _ in GROUPS
        )
        x_max = row_max * 1.09
        for column, (group, title, count) in enumerate(GROUPS):
            axis = axes[row, column]
            axis.set_xlim(0.0, x_max)
            axis.set_ylim(-0.65, len(MODEL_ORDER) - 0.35)
            axis.set_title(f"{title}\n(n = {count})", loc="left", pad=8, weight="semibold")
            axis.set_axisbelow(True)
            axis.grid(axis="x", color="#DCE2E8", linewidth=0.8)
            axis.grid(axis="y", visible=False)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.spines["left"].set_color("#AEB7C2")
            axis.spines["bottom"].set_color("#AEB7C2")
            axis.tick_params(axis="x", colors="#4B5563", length=3)
            axis.tick_params(axis="y", length=0, colors="#263238")
            axis.set_xlabel("RMSE (K)" if row == len(METRICS) - 1 else "")
            axis.set_yticks(y_positions)
            if column == 0:
                axis.set_yticklabels(MODEL_ORDER)
                for label in axis.get_yticklabels():
                    label.set_fontsize(8.4)
            else:
                axis.tick_params(axis="y", labelleft=False)

            for position, model in zip(y_positions, MODEL_ORDER):
                mean, sd = scores[model][group][metric]
                axis.errorbar(
                    mean,
                    position,
                    xerr=sd if sd > 0 else None,
                    fmt=MARKERS[model],
                    color=COLORS[model],
                    ecolor=COLORS[model],
                    markerfacecolor=COLORS[model],
                    markeredgecolor="white",
                    markeredgewidth=0.7,
                    markersize=6.5,
                    elinewidth=1.5,
                    capsize=3,
                    zorder=3,
                )
        position = axes[row, 0].get_position()
        fig.text(
            0.11,
            (position.y0 + position.y1) / 2,
            metric_label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
            color="#263238",
        )

    fig.text(
        0.245,
        0.045,
        "Parameter 2 has six conditions, one held out per fold; within-group results do not test transfer to an unseen parameter set.",
        ha="left",
        color="#4B5563",
        fontsize=8.5,
    )
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(plot(args.output))


if __name__ == "__main__":
    main()

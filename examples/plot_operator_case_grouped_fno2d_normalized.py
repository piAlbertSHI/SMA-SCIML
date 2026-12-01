"""Plot the fold-local input-scaling ablation beside matched WP4 models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARITY_SUMMARY = ROOT / "evidence/local_studies/operator_case_grouped_parity_20261201_r2/summary.json"
NORMALIZED_SUMMARY = ROOT / "evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/summary.json"
DEFAULT_OUTPUT = ROOT / "assets/research_v1/operator_case_grouped_fno2d_normalized_20261201_r1.png"
MODEL_ORDER = (
    "dense_mlp",
    "fourier_feature_operator",
    "deeponet",
    "POD_Ridge",
    "FNO2D_entry_normalized",
    "FNO2D_original_raw_entry",
    "persistence",
)
MODEL_LABELS = {
    "dense_mlp": "Dense field MLP",
    "fourier_feature_operator": "Fourier-feature operator",
    "deeponet": "DeepONet",
    "POD_Ridge": "POD / Ridge",
    "FNO2D_entry_normalized": "Space-time FNO · normalized entry",
    "FNO2D_original_raw_entry": "Space-time FNO · raw entry",
    "persistence": "Entry persistence",
}
COLORS = {
    "dense_mlp": "#007C91",
    "fourier_feature_operator": "#D17A00",
    "deeponet": "#6B62A8",
    "POD_Ridge": "#39845B",
    "FNO2D_entry_normalized": "#A94D4D",
    "FNO2D_original_raw_entry": "#D18A8A",
    "persistence": "#777777",
}
METRICS = (
    ("field_rmse_K", "Full field"),
    ("sma_rmse_K", "SMA field"),
    ("htf_rmse_K", "HTF field"),
)


def _metric(parity: dict, normalized: dict, model: str, metric: str) -> tuple[float, float]:
    if model in ("dense_mlp", "fourier_feature_operator", "deeponet"):
        value = parity["models"][model]["pooled_oof_mean_sd_across_seeds"][metric]
    elif model == "FNO2D_entry_normalized":
        value = normalized["normalized_fno2d"]["pooled_oof_mean_sd_across_seeds"][metric]
    elif model == "FNO2D_original_raw_entry":
        value = parity["models"]["FNO2D_reference"]["pooled_oof_mean_sd_across_seeds"][metric]
    else:
        score = parity["matched_baselines_from_reference_screen"][model]["pooled_oof_scores"]
        return float(score[metric]), 0.0
    return float(value["mean"]), float(value["sd"])


def plot(parity_path: Path, normalized_path: Path, output_path: Path) -> dict[str, str | int]:
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    normalized = json.loads(normalized_path.read_text(encoding="utf-8"))
    if parity.get("status") != "completed_case_grouped_operator_parity":
        raise ValueError("the operator-parity summary is not marked complete")
    if normalized.get("status") != "completed_normalized_fno2d_operator_parity":
        raise ValueError("the normalized FNO2D summary is not marked complete")
    if parity.get("official_test_labels_loaded") or normalized.get("official_test_labels_loaded"):
        raise ValueError("official test labels were unexpectedly loaded")
    if parity.get("fresh_solver_calls") != 0 or normalized.get("fresh_solver_calls") != 0:
        raise ValueError("the source studies record physical-solver calls")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite an existing figure: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.5), sharey=True)
    y = np.arange(len(MODEL_ORDER), dtype=float)
    for axis, (metric, title) in zip(axes, METRICS):
        for index, model in enumerate(MODEL_ORDER):
            mean, sd = _metric(parity, normalized, model, metric)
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
            axis.annotate(
                f"{mean:.2f}",
                (mean + sd + 0.055, y[index]),
                va="center",
                fontsize=8.2,
                color="#30343B",
            )
        axis.set_title(title, fontsize=11, pad=10, weight="semibold")
        axis.set_xlim(0, 6.7)
        axis.set_xticks(np.arange(0, 6.1, 1.0))
        axis.set_xlabel("Out-of-fold RMSE (K)", fontsize=9)
        axis.grid(axis="x", color="#DDE2E7", linewidth=0.8)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        axis.spines["left"].set_color("#B9C0C8")
        axis.spines["bottom"].set_color("#B9C0C8")
        axis.tick_params(axis="both", labelsize=8.5, length=0, pad=6)
    axes[0].set_yticks(y, [MODEL_LABELS[name] for name in MODEL_ORDER])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Model", fontsize=9)
    fig.suptitle("Case-grouped field comparison after input-scale matching", x=0.5, y=0.98, fontsize=14, weight="semibold")
    fig.text(
        0.5,
        0.025,
        "Four complete-case folds; eight archived cases. Neural intervals show across-seed SD, not case-sampling uncertainty.",
        ha="center",
        fontsize=8.3,
        color="#545B64",
    )
    fig.tight_layout(rect=(0.015, 0.075, 0.995, 0.94), w_pad=1.5)
    fig.savefig(output_path, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return {
        "status": "created_normalized_fno2d_operator_parity_figure",
        "parity_summary": str(parity_path),
        "normalized_fno2d_summary": str(normalized_path),
        "output": str(output_path),
        "models": len(MODEL_ORDER),
        "metrics": len(METRICS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity-summary", type=Path, default=PARITY_SUMMARY)
    parser.add_argument("--normalized-summary", type=Path, default=NORMALIZED_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    paths = [args.parity_summary.resolve(), args.normalized_summary.resolve(), args.output.resolve()]
    if any(not path.is_relative_to(ROOT.resolve()) for path in paths):
        raise ValueError("input and figure paths must remain inside the repository workspace")
    print(json.dumps(plot(*paths), indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

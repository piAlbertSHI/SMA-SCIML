"""Render the saved HTF objective-tradeoff figure for the project gallery."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GRADIENT_RESULTS = ROOT / "evidence/local_studies/hro_c3s4_htf_gradient_localization_20261128_r1/results.json"
PROXY_RESULTS = ROOT / "evidence/local_studies/hro_htf_mid_proxy_gradient_20261128_r1/results.json"
DEFAULT_OUTPUT = ROOT / "assets/research_v1/hro_htf_gradient_tradeoff_heatmap.png"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    gradient = _read(GRADIENT_RESULTS)
    proxy = _read(PROXY_RESULTS)
    runs = ["composite_source", "matched_continuation_control", "matched_early_outer_htf"]
    run_labels = ["Composite\nsource", "Matched\ncontrol", "Early-outer\nbranch"]
    relation_names = [
        "Fit joint → c3s4 future",
        "Fit joint → c3s4 entry",
        "c3s4 entry → future",
        "c3s4 early outer → future",
        "c3s4 mid → future",
    ]
    relation_keys = [
        "fit_base_vs_c3s4_future",
        "fit_base_vs_c3s4_entry",
        "c3s4_entry_vs_future",
        "c3s4_early_outer_vs_future",
        "c3s4_mid_vs_future",
    ]
    cosine = np.asarray([
        [gradient["aggregate"][run]["relations"][key]["mean"] for run in runs]
        for key in relation_keys
    ])
    proxy_keys = ["base_vs_mid", "entry_vs_mid", "mid_vs_future", "early_outer_vs_mid"]
    proxy_labels = ["Fit joint → mid proxy", "Fit entry → mid proxy", "Mid proxy → future", "Early outer → mid proxy"]
    proxy_cosine = np.asarray([proxy["aggregate"]["relations"][key]["mean"] for key in proxy_keys])[:, None]

    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [2.3, 1.0]},
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.13, right=0.87, bottom=0.19, top=0.82, wspace=0.38)
    fig.patch.set_facecolor("#fbfaf7")
    for axis in axes:
        axis.set_facecolor("#fbfaf7")
    cmap = plt.get_cmap("RdBu_r")
    norm = plt.Normalize(-1.0, 1.0)
    left = axes[0]
    image = left.imshow(cosine, cmap=cmap, norm=norm, aspect="auto")
    left.set_xticks(range(len(run_labels)), run_labels, fontsize=9)
    left.set_yticks(range(len(relation_names)), relation_names, fontsize=9)
    left.set_title("Historical c3s4 gradient alignment", fontsize=12, weight="bold", pad=12)
    left.set_xlabel("Saved checkpoint group", fontsize=9)
    left.set_ylabel("Objective relation", fontsize=9)
    for row in range(cosine.shape[0]):
        for col in range(cosine.shape[1]):
            value = cosine[row, col]
            left.text(col, row, f"{value:+.2f}", ha="center", va="center",
                      color="white" if abs(value) > 0.52 else "#202020", fontsize=9, weight="bold")

    right = axes[1]
    image2 = right.imshow(proxy_cosine, cmap=cmap, norm=norm, aspect="auto")
    right.set_xticks([0], ["c2s4\nfit audit"], fontsize=9)
    right.set_yticks(range(len(proxy_labels)), proxy_labels, fontsize=9)
    right.set_title("Proposed mid-time proxy", fontsize=12, weight="bold", pad=12)
    right.set_xlabel("Three-seed mean", fontsize=9)
    for row, value in enumerate(proxy_cosine[:, 0]):
        right.text(0, row, f"{value:+.2f}", ha="center", va="center",
                   color="white" if abs(value) > 0.52 else "#202020", fontsize=9, weight="bold")

    colorbar = fig.colorbar(image, ax=axes, shrink=0.82, pad=0.02)
    colorbar.set_label("Gradient cosine", fontsize=9)
    fig.suptitle(
        "HTF objective trade-off map",
        fontsize=15, weight="bold", color="#1d2630",
    )
    fig.text(
        0.5, 0.015,
        "Positive values align local descent directions; negative values indicate a trade-off.",
        ha="center", va="bottom", fontsize=8.5, color="#4b5563",
    )
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, facecolor=fig.get_facecolor(), bbox_inches="tight")
    vector_output = output.with_suffix(".svg")
    fig.savefig(vector_output, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    manifest = output.with_name(f"{output.stem}_manifest.json")
    manifest.write_text(json.dumps({
        "figure": output.relative_to(ROOT).as_posix(),
        "figure_sha256": _sha256(output),
        "vector_figure": vector_output.relative_to(ROOT).as_posix(),
        "vector_figure_sha256": _sha256(vector_output),
        "generator": Path(__file__).relative_to(ROOT).as_posix(),
        "generator_sha256": _sha256(Path(__file__)),
        "input_sha256": {
            GRADIENT_RESULTS.relative_to(ROOT).as_posix(): _sha256(GRADIENT_RESULTS),
            PROXY_RESULTS.relative_to(ROOT).as_posix(): _sha256(PROXY_RESULTS),
        },
    }, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "output": str(output.relative_to(ROOT)).replace("\\", "/"),
        "vector_output": str(vector_output.relative_to(ROOT)).replace("\\", "/"),
        "manifest": str(manifest.relative_to(ROOT)).replace("\\", "/"),
        "gradient_results": str(GRADIENT_RESULTS.relative_to(ROOT)).replace("\\", "/"),
        "proxy_results": str(PROXY_RESULTS.relative_to(ROOT)).replace("\\", "/"),
        "cosine_range": [float(np.min(cosine)), float(np.max(cosine))],
        "proxy_cosine_range": [float(np.min(proxy_cosine)), float(np.max(proxy_cosine))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(render(args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

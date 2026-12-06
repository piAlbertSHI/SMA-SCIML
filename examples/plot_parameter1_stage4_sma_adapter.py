"""Plot a report-facing Parameter 1 or Parameter 2 stage-4 SMA error map."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .hro_internal_validation import VALIDATION_CASE_IDS, _case_subset
from .hro_parameter1_stage4_sma_adapter_screen import _material, _prediction, _source_path
from .multicycle_multistep import ROOT
from .train_hierarchical import training_data
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUTS = {
    "1": ROOT / "assets/research_v1/parameter1_cooling_stage_sma_adapter_error_map.png",
    "2": ROOT / "assets/research_v1/parameter2_cooling_stage_sma_adapter_error_map.png",
}
ADAPTER_ROOTS = {
    "1": ROOT / "evidence/local_studies/hro_parameter1_stage4_sma_distilled_adapter_20261130_r1",
    "2": ROOT / "evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1",
}
ADAPTER_CANDIDATES = {
    "1": "parameter_1_stage4_sma_adapter_scale_010",
    "2": "parameter_2_stage4_sma_adapter_scale_010",
}
SEEDS = (20261121, 20261122, 20261123)


def run(parameter: str = "1", output: Path | None = None) -> Path:
    if parameter not in DEFAULT_OUTPUTS:
        raise ValueError("parameter must be 1 or 2")
    if output is None:
        output = DEFAULT_OUTPUTS[parameter]
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays, all_ids, _ = training_data()
    validation = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    target_material = "recA" if parameter == "1" else "recAS"
    target_label = f"Parameter {parameter}"
    target_index = next(
        index for index, case_id in enumerate(VALIDATION_CASE_IDS)
        if _material(case_id) == target_material
    )
    truth = validation["fields"].numpy()[target_index, 3, 0]
    control_errors = []
    adapter_errors = []
    for seed in SEEDS:
        control = HierarchicalStateOperator.load(_source_path(seed))
        adapter = HierarchicalStateOperator.load(
            ADAPTER_ROOTS[parameter] / ADAPTER_CANDIDATES[parameter] / f"s{seed}" / "model.pt"
        )
        control_prediction = _prediction(control, validation, list(VALIDATION_CASE_IDS))
        adapter_prediction = _prediction(adapter, validation, list(VALIDATION_CASE_IDS))
        control_errors.append(control_prediction["fields"][target_index, 3, 0] - truth)
        adapter_errors.append(adapter_prediction["fields"][target_index, 3, 0] - truth)
    control_rmse = np.sqrt(np.mean(np.square(np.asarray(control_errors)), axis=0))
    adapter_rmse = np.sqrt(np.mean(np.square(np.asarray(adapter_errors)), axis=0))
    improvement = control_rmse - adapter_rmse
    times = np.linspace(0.0, 1.0, control_rmse.shape[0])
    radius = np.linspace(0.0, 1.0, control_rmse.shape[1])
    extent = [radius[0], radius[-1], times[0], times[-1]]

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 150})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), constrained_layout=True)
    vmax = float(max(control_rmse.max(), adapter_rmse.max()))
    for axis, image, title in (
        (axes[0], control_rmse, "Matched control"),
        (axes[1], adapter_rmse, f"{target_label} adapter"),
    ):
        plot = axis.imshow(image, origin="lower", aspect="auto", extent=extent,
                           cmap="magma", vmin=0.0, vmax=vmax)
        axis.set_title(title)
        axis.set_xlabel("Normalized radius")
        axis.set_ylabel("Normalized stage time")
        fig.colorbar(plot, ax=axis, label="RMSE (K)", fraction=0.046, pad=0.04)
    limit = float(max(abs(improvement.min()), abs(improvement.max())))
    plot = axes[2].imshow(improvement, origin="lower", aspect="auto", extent=extent,
                          cmap="coolwarm", vmin=-limit, vmax=limit)
    axes[2].set_title("Absolute improvement (positive = lower error)")
    axes[2].set_xlabel("Normalized radius")
    axes[2].set_ylabel("Normalized stage time")
    fig.colorbar(plot, ax=axes[2], label="RMSE improvement (K)", fraction=0.046, pad=0.04)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-parameter", choices=("1", "2"), default="1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(run(args.target_parameter, args.output))

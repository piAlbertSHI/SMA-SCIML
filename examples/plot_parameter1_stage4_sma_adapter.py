"""Plot the report-facing Parameter 1 stage-4 SMA adapter error map."""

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


DEFAULT_OUTPUT = ROOT / "assets/research_v1/parameter1_stage4_sma_adapter_error_map.png"
ADAPTER_ROOT = ROOT / "evidence/local_studies/hro_parameter1_stage4_sma_distilled_adapter_20261130_r1"
ADAPTER_CANDIDATE = "parameter_1_stage4_sma_adapter_scale_010"
SEEDS = (20261121, 20261122, 20261123)


def run(output: Path = DEFAULT_OUTPUT) -> Path:
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays, all_ids, _ = training_data()
    validation = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    parameter_1_index = next(
        index for index, case_id in enumerate(VALIDATION_CASE_IDS)
        if _material(case_id) == "recA"
    )
    truth = validation["fields"].numpy()[parameter_1_index, 3, 0]
    control_errors = []
    adapter_errors = []
    for seed in SEEDS:
        control = HierarchicalStateOperator.load(_source_path(seed))
        adapter = HierarchicalStateOperator.load(
            ADAPTER_ROOT / ADAPTER_CANDIDATE / f"s{seed}" / "model.pt"
        )
        control_prediction = _prediction(control, validation, list(VALIDATION_CASE_IDS))
        adapter_prediction = _prediction(adapter, validation, list(VALIDATION_CASE_IDS))
        control_errors.append(control_prediction["fields"][parameter_1_index, 3, 0] - truth)
        adapter_errors.append(adapter_prediction["fields"][parameter_1_index, 3, 0] - truth)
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
        (axes[1], adapter_rmse, "Parameter 1 adapter"),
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
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(run(args.output))

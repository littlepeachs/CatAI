import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde


def main():
    parser = argparse.ArgumentParser(description="Reproduce the Fig. 3d activity parity plot")
    here = Path(__file__).resolve().parent
    parser.add_argument("--csv", type=Path, default=here / "Fig3d_268.csv")
    parser.add_argument("--output-dir", type=Path, default=here)
    args = parser.parse_args()
    plt.switch_backend("Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / "Fig3d_268"
    with args.csv.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    reference_key = "reference_activity_original_1e4_kg_per_mol_h"
    prediction_key = "model_predicted_activity_1e4_kg_per_mol_h"
    reference, prediction = np.array(
        [(row[reference_key], row[prediction_key]) for row in rows], dtype=float
    ).T
    split = np.array([row["split"] for row in rows])
    residual = prediction - reference
    absolute_error = np.abs(residual)
    limits = (0, 120)
    visible = ((reference >= limits[0]) & (reference <= limits[1])
               & (prediction >= limits[0]) & (prediction <= limits[1]))

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 12,
        "axes.linewidth": 0.95, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(6, 5.9), facecolor="white")
    scatter = fig.add_axes([0.19, 0.2515, 0.655, 0.666])
    density_x = fig.add_axes([0.19, 0.9175, 0.655, 0.0634], sharex=scatter)
    density_y = fig.add_axes([0.845, 0.2515, 0.057, 0.666], sharey=scatter)
    errors = fig.add_axes([0.19, 0.115, 0.655, 0.118], sharex=scatter)

    ticks = np.arange(limits[0], limits[1] + 1, 20)
    scatter.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks)
    scatter.plot(limits, limits, "--", color="#9e9e9e", lw=1.45, zorder=0)
    for value in (-30, 0, 30):
        errors.axhline(value, color="#9e9e9e", linestyle="--", lw=1, zorder=0)

    for key, label, color, marker in [
        ("test", "Test", "#E29135", "o"),
        ("val", "Validation", "#72B063", "s"),
        ("train", "Train", "#719AAC", "^"),
    ]:
        member = split == key
        style = dict(color=color, marker=marker, alpha=0.58)
        mae = absolute_error[member].mean()
        plotted = member & visible
        scatter.scatter(reference[plotted], prediction[plotted], s=24, linewidths=0.5,
                        label=f"{label} ({mae:.2f})", **style)
        errors.scatter(reference[plotted], residual[plotted], s=15, linewidths=0.45, **style)

    scatter.legend(loc="upper left", title="Full-split MAE", title_fontsize=10,
                   fontsize=11, framealpha=0.8, edgecolor="#cccccc")
    scatter.text(0.95, 0.10, f"Total MAE {absolute_error.mean():.2f}",
                 transform=scatter.transAxes, fontsize=17, weight="bold",
                 ha="right", va="bottom")
    scatter.set_ylabel("Predicted Activity", fontsize=16, weight="bold")
    scatter.tick_params(axis="x", labelbottom=False)
    scatter.spines[["top", "right"]].set_visible(False)

    grid = np.linspace(*limits, 350)
    density_color = "#A5C2E4"
    reference_density = gaussian_kde(reference[visible])(grid)
    prediction_density = gaussian_kde(prediction[visible])(grid)
    density_x.fill_between(grid, reference_density, color=density_color, alpha=0.5)
    density_x.plot(grid, reference_density, color=density_color, lw=1)
    density_x.set_ylim(0, reference_density.max() * 1.12)
    density_x.set_axis_off()
    density_y.fill_betweenx(grid, prediction_density, color=density_color, alpha=0.5)
    density_y.plot(prediction_density, grid, color=density_color, lw=1)
    density_y.set_xlim(0, prediction_density.max() * 1.12)
    density_y.set_axis_off()

    displayed_residual = residual[visible]
    errors.set_ylim(min(-40, displayed_residual.min() - 5), max(40, displayed_residual.max() + 5))
    errors.set_yticks([-30, 0, 30, 60])
    errors.set_xlabel("Reference Activity", fontsize=14, weight="bold")
    errors.set_ylabel("Errors", fontsize=14, weight="bold")

    fig.savefig(base.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(base.with_suffix(".png"), dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()

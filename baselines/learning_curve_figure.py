"""Learning-curve figure: training MSE and 2025 validation MAE by epoch, seed 42, no early stopping.
Usage: python3 -I learning_curve_figure.py CURVES_CSV OUT_PNG
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

curves = pd.read_csv(sys.argv[1])
SERIES = [  # (architecture, label, color, linestyle) - fixed categorical order
    ("flat_mlp", "Flat MLP (8,804)", "#257de0", "-"),
    ("flat_mlp_46x32", "Flat MLP, shrunk (6,374)", "#f47230", "--"),
    ("aggregate_mlp", "Aggregate MLP (4,196)", "#00b894", "-."),
    ("matchup_encoder", "Matchup encoder (6,404)", "#f2a600", ":"),
]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})

fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.3))
for ax, column, ylabel in [(axes[0], "train_mse", "Training MSE"),
                           (axes[1], "validation_mae", "2025 validation MAE")]:
    for name, label, color, style in SERIES:
        g = curves[curves.architecture == name]
        ax.plot(g.epoch, g[column], color=color, linestyle=style, linewidth=1.6, label=label)
        if column == "validation_mae":
            best = g.loc[g.validation_mae.idxmin()]
            ax.plot(best.epoch, best.validation_mae, "o", markersize=4.5, color=color,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    ax.set(xlabel="Epoch", ylabel=ylabel, xlim=(0, 81),
           ylim=(3.0, 4.2) if column == "train_mse" else (1.49, 1.63))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=2, rect=(0, 0, 1, 0.9))
fig.savefig(sys.argv[2], dpi=300)

# one-column version of the learning-curve figure for the paper
# usage: python learning_curve_col_figure.py learning_curves.csv learning_curves_col.png
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

curves = pd.read_csv(sys.argv[1])
SERIES = [
    ("flat_mlp", "Flat MLP (8,804)", "#257de0", "-"),
    ("flat_mlp_46x32", "Flat, shrunk (6,374)", "#f47230", "--"),
    ("aggregate_mlp", "Aggregate (4,196)", "#00b894", "-."),
    ("matchup_encoder", "Encoder (6,404)", "#f2a600", ":"),
]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(2, 1, figsize=(3.25, 3.6), sharex=True)
for ax, column, ylabel in [(axes[0], "train_mse", "Training MSE"), (axes[1], "validation_mae", "2025 val. MAE")]:
    for name, label, color, style in SERIES:
        g = curves[curves.architecture == name]
        ax.plot(g.epoch, g[column], color=color, linestyle=style, linewidth=1.5, label=label)
        if column == "validation_mae":
            b = g.loc[g.validation_mae.idxmin()]
            ax.plot(b.epoch, b.validation_mae, "o", markersize=4.5, color=color,
                    markeredgecolor="white", markeredgewidth=1.0, zorder=3)
    ax.set(ylabel=ylabel, xlim=(0, 81), ylim=(3.0, 4.2) if column == "train_mse" else (1.49, 1.63))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[1].set_xlabel("Epoch")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.54, 1.0),
           handlelength=2.2, columnspacing=1.0)
fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.9))
fig.savefig(sys.argv[2], dpi=300)

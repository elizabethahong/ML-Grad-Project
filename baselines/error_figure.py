"""Figure replacing Table 5: LightGBM 2025 mean error by group with 95% game-bootstrap intervals.
Usage: python3 -I error_figure.py ERROR_CI_CSV OUT_PNG
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv(sys.argv[1])
TARGETS = [("hits", "Hits"), ("strikeouts", "Strikeouts"), ("walks", "Walks"), ("earned_runs", "Earned runs")]
BLOCKS = [("outing", "Outing length"), ("phase", "Time of season"), ("history", "Starts in past year")]
LABELS = {"< 5 IP": "< 5 IP", "5-5.2 IP": "5–5.2 IP", "6+ IP": "6+ IP", "Mar-Apr": "Mar–Apr",
          "May-Jul": "May–Jul", "Aug-Sep": "Aug–Sep", "< 10 starts": "< 10", "10-24": "10–24", "25+": "25+"}
POINT, INK, MUTED, GRID = "#257de0", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK})

# y positions: blocks separated by a gap
ypos, ylabels, block_mid, y = [], [], [], 0.0
for split, _ in BLOCKS:
    rows = d[d.split == split]
    start = y
    for g in rows.group:
        ypos.append(y)
        ylabels.append(LABELS[g])
        y += 1
    block_mid.append((start, y - 1))
    y += 0.8

fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.5), sharey=True)
for ax, (t, title) in zip(axes, TARGETS):
    ax.axvline(0, color=MUTED, linewidth=0.8)
    lo, hi, est = d[f"{t}_lo"], d[f"{t}_hi"], d[f"{t}_bias"]
    ax.hlines(ypos, lo, hi, color=POINT, linewidth=2.6, alpha=0.45)
    ax.plot(est, ypos, "o", color=POINT, markersize=3.2)
    ax.set_title(title, fontsize=8)
    ax.set_xlim(-1.35, 1.35)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Mean error")
axes[0].set_yticks(ypos, ylabels)
axes[0].invert_yaxis()
for (first, last), (_, name) in zip(block_mid, BLOCKS):
    axes[0].annotate(name, xy=(0, first - 0.75), xycoords=("axes fraction", "data"),
                     xytext=(-48, 0), textcoords="offset points", fontsize=7, color=MUTED,
                     ha="left", va="center", annotation_clip=False)
fig.tight_layout(w_pad=0.8)
fig.subplots_adjust(left=0.1)
fig.savefig(sys.argv[2], dpi=300)

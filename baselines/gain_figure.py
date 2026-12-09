# lineup gain (pitcher only -> combined) with 95% game-bootstrap intervals, 2025 and 2026
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = {"ridge": "Ridge", "random forest": "Random forest", "lightgbm": "LightGBM"}
COLORS = {"ridge": "#9cc3ef", "random forest": "#5b9be3", "lightgbm": "#1f5fae"}
TARGETS = {"hits": "Hits", "strikeouts": "Strikeouts", "walks": "Walks", "earned_runs": "Earned runs"}

plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(7, 2.3), sharey=True)
x = np.arange(len(TARGETS))
w = 0.26
for ax, season in zip(axes, [2025, 2026]):
    b = pd.read_csv(HERE / f"bootstrap_{season}.csv")
    b = b[b.comparison == "pitcher only -> combined"].set_index(["model", "target"])
    for i, m in enumerate(MODELS):
        r = b.loc[m].reindex(list(TARGETS))
        err = np.vstack([r["gain %"] - r["ci low"], r["ci high"] - r["gain %"]])
        ax.bar(x + (i - 1) * w, r["gain %"], w, color=COLORS[m], label=MODELS[m],
               yerr=err, capsize=2, error_kw={"elinewidth": 0.7, "capthick": 0.7})
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x, TARGETS.values())
    ax.set_title(f"{season} ({'validation' if season == 2025 else 'test'})", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.set_axisbelow(True)
axes[0].set_ylabel("RMSE reduction from lineup (%)")
axes[0].legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(HERE / "lineup_gain.png", dpi=300)

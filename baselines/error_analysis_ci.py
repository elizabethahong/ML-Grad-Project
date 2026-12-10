"""Table 5 (LightGBM 2025 mean error by group) with 95% game-level bootstrap intervals.

Refits LightGBM exactly as baselines/error_analysis.py does, checks that the mean errors
match baselines/error_analysis_2025.csv, then resamples 2025 games (both starters together)
2,000 times to get an interval for each group's mean error.
Usage: python3 -I error_analysis_ci.py REPO_DIR OUT_CSV
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "baselines"))
from data import FEATURES, load_splits  # noqa: E402
from eval import TARGETS  # noqa: E402

splits = load_splits(REPO / "data" / "starts_dataset.csv.gz")
train, val = splits["train"], splits["val"].reset_index(drop=True)
PARAMS = {"hits": (4, 0.02, 662), "strikeouts": (15, 0.05, 152), "walks": (15, 0.05, 54), "earned_runs": (15, 0.05, 123)}
err = {}
for t, (leaves, lr, trees) in PARAMS.items():
    m = lgb.LGBMRegressor(n_estimators=trees, num_leaves=leaves, learning_rate=lr, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
    err[t] = m.fit(train[FEATURES], train[t]).predict(val[FEATURES]) - val[t].to_numpy()

outs = pd.read_csv(REPO / "data" / "raw" / "starts_2025.csv.gz")[["game_pk", "pitcher_id", "outs"]]
val = val.merge(outs, on=["game_pk", "pitcher_id"], how="left", validate="one_to_one")
groups = pd.DataFrame({
    "outing": pd.cut(val.outs, [-1, 14, 17, 99], labels=["< 5 IP", "5-5.2 IP", "6+ IP"]),
    "phase": pd.cut(val.date.dt.month, [0, 4, 7, 12], labels=["Mar-Apr", "May-Jul", "Aug-Sep"]),
    "history": pd.cut(val.p_n_starts, [-1, 9, 24, 999], labels=["< 10 starts", "10-24", "25+"]),
})

# game-level bootstrap: resample games, keep both starters of a game together
rng = np.random.default_rng(0)
games = val.game_pk.to_numpy()
uniq, inverse = np.unique(games, return_inverse=True)
B = 2000
counts = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(B)])
weights = counts[:, inverse]  # (B, n_starts): times each start is drawn

rows = []
for split in groups:
    for level in groups[split].cat.categories:
        mask = (groups[split] == level).to_numpy()
        row = {"split": split, "group": level, "n": int(mask.sum())}
        for t in TARGETS:
            e = err[t][mask]
            w = weights[:, mask]
            boot = (w * e).sum(axis=1) / w.sum(axis=1)
            row[f"{t}_bias"] = e.mean()
            row[f"{t}_lo"], row[f"{t}_hi"] = np.percentile(boot, [2.5, 97.5])
        rows.append(row)
table = pd.DataFrame(rows)

ref = pd.read_csv(REPO / "baselines" / "error_analysis_2025.csv")
for t in TARGETS:
    assert np.allclose(table[f"{t}_bias"].round(3), ref[f"{t}_bias"], atol=1e-3), t
print("Mean errors match error_analysis_2025.csv")
table.round(3).to_csv(sys.argv[2], index=False)
print(table.round(2).to_string())

# experiments added after peer review: R^2, errors by history, pitcher-clustered bootstrap,
# a Marcel-style baseline and an outing-length (two-stage) model
# every setting is chosen on 2025; 2026 is only scored with the frozen settings
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import FEATURES, TRAIN_SEASONS, load_splits
from eval import TARGETS

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
SEED = 0
RAW_COLS = {"hits": "h", "strikeouts": "k", "walks": "bb", "earned_runs": "er"}

splits = load_splits(include_test=True)
raw = pd.concat(pd.read_csv(ROOT / "data" / "raw" / f"starts_{s}.csv.gz") for s in range(2021, 2027))
raw["date"] = pd.to_datetime(raw.date)
for k in splits:
    splits[k] = splits[k].merge(raw[["game_pk", "pitcher_id", "outs", "bf"]], on=["game_pk", "pitcher_id"], how="left")
train, val, test = splits["train"], splits["val"], splits["test"]
EVAL = {2025: val, 2026: test}

PITCHER = [c for c in FEATURES if not c.startswith("lu_")]
LINEUP = [c for c in FEATURES if c.startswith("lu_")]
RIDGE_EXP = {"pitcher only": [3, 1.5, -2, 3.5], "combined": [3, 3, 1.5, 3.5]}
LGB_P = {"pitcher only": [(7, 0.02, 365), (7, 0.02, 268), (4, 0.02, 339), (15, 0.02, 320)],
         "combined": [(4, 0.02, 662), (15, 0.05, 152), (15, 0.05, 54), (15, 0.05, 123)]}
RF_COMBINED = [(12, 20, 0.2), (12, 5, 0.33), (12, 100, 0.33), (12, 50, 0.2)]


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p):
    y = np.asarray(y)
    return 1 - np.mean((y - p) ** 2) / np.var(y)


def lgbm(leaves, lr, trees):
    return lgb.LGBMRegressor(n_estimators=trees, num_leaves=leaves, learning_rate=lr, min_child_samples=50,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)


def frozen_preds(name, cols, frames):
    if name == "ridge":
        alpha = [10.0 ** e for e in RIDGE_EXP["combined" if cols == FEATURES else "pitcher only"]]
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(train[cols], train[TARGETS])
        return [m.predict(f[cols]) for f in frames]
    out = [[] for _ in frames]
    for j, t in enumerate(TARGETS):
        if name == "random forest":
            d, leaf, mf = RF_COMBINED[j]
            m = RandomForestRegressor(n_estimators=300, max_depth=d, min_samples_leaf=leaf, max_features=mf,
                                      n_jobs=-1, random_state=SEED)
        else:
            m = lgbm(*LGB_P["combined" if cols == FEATURES else "pitcher only"][j])
        m.fit(train[cols], train[t])
        for i, f in enumerate(frames):
            out[i].append(m.predict(f[cols]))
    return [np.column_stack(o) for o in out]


preds = {}
for name in ["ridge", "random forest", "lightgbm"]:
    preds[name, "combined"] = dict(zip(EVAL, frozen_preds(name, FEATURES, [val, test])))
for name in ["ridge", "lightgbm"]:
    preds[name, "pitcher only"] = dict(zip(EVAL, frozen_preds(name, PITCHER, [val, test])))

# 1. R^2 for the linear and tree models
rows = []
for (name, fs), p in preds.items():
    if fs != "combined":
        continue
    for season, f in EVAL.items():
        rows.append({"model": name, "season": season, **{t: r2(f[t], p[season][:, j]) for j, t in enumerate(TARGETS)}})
r2_table = pd.DataFrame(rows).round(3)
r2_table.to_csv(OUT / "r2_linear_tree.csv", index=False)
print(r2_table.to_string(), "\n")

# 2. MAE and RMSE by pitcher history (LightGBM, combined)
rows = []
for season, f in EVAL.items():
    p = preds["lightgbm", "combined"][season]
    grp = pd.cut(f.p_n_starts, [-1, 9, 24, 999], labels=["< 10 starts", "10-24", "25+"])
    for level, idx in f.groupby(grp, observed=True).groups.items():
        row = {"season": season, "group": level, "n": len(idx)}
        for j, t in enumerate(TARGETS):
            err = p[idx, j] - f.loc[idx, t].values
            row[f"{t}_mae"] = np.abs(err).mean()
            row[f"{t}_rmse"] = np.sqrt((err ** 2).mean())
        rows.append(row)
hist = pd.DataFrame(rows).round(3)
hist.to_csv(OUT / "errors_by_history.csv", index=False)
print(hist.to_string(), "\n")


# 3. lineup gain with games resampled (as before) and with pitchers resampled
def pct_gain(y, a, b):
    return 100 * (1 - rmse(y, b) / rmse(y, a))


def boot_gain(f, a, b, cluster, n=2000):
    rng = np.random.default_rng(SEED)
    groups = list(f.groupby(cluster).indices.values())
    out = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        out.append([pct_gain(f[t].values[idx], a[idx, j], b[idx, j]) for j, t in enumerate(TARGETS)])
    return np.array(out)


rows = []
for season, f in EVAL.items():
    for name in ["ridge", "lightgbm"]:
        a, b = preds[name, "pitcher only"][season], preds[name, "combined"][season]
        for cluster in ["game_pk", "pitcher_id"]:
            g = boot_gain(f, a, b, cluster)
            for j, t in enumerate(TARGETS):
                rows.append({"season": season, "model": name, "cluster": cluster.replace("_pk", "").replace("_id", ""),
                             "target": t, "gain %": pct_gain(f[t], a[:, j], b[:, j]),
                             "ci low": np.percentile(g[:, j], 2.5), "ci high": np.percentile(g[:, j], 97.5),
                             "share <= 0": (g[:, j] <= 0).mean()})
cb = pd.DataFrame(rows).round(3)
cb.to_csv(OUT / "bootstrap_by_cluster.csv", index=False)
print(cb.to_string(), "\n")

# 4. Marcel-style pitcher baseline: per-batter-faced rates from the current season to date and the two
# previous seasons, weighted 5/4/3 and shrunk toward the training league rate; times expected batters faced
starts = raw.sort_values(["pitcher_id", "date", "game_pk"]).reset_index(drop=True)
stats = ["bf", "h", "k", "bb", "er"]
season_tot = starts.groupby(["pitcher_id", "season"])[stats + ["outs"]].sum()
season_tot["n"] = starts.groupby(["pitcher_id", "season"]).size()
cum = starts.groupby(["pitcher_id", "season"])[stats].cumsum() - starts[stats]
cum["n"] = starts.groupby(["pitcher_id", "season"]).cumcount()
lg = starts[starts.season.isin(TRAIN_SEASONS)]
lg_rate = {s: lg[s].sum() / lg.bf.sum() for s in ["h", "k", "bb", "er"]}
lg_bf = lg.bf.mean()


def weighted_totals(w):
    tot = cum.mul(w[0])
    for lag, wl in zip([1, 2], w[1:]):
        prev = season_tot.reindex(pd.MultiIndex.from_arrays([starts.pitcher_id, starts.season - lag]))
        tot += prev[stats + ["n"]].fillna(0).to_numpy() * wl
    return tot


def marcel(rate_k, bf_k, w=(5, 4, 3)):
    tot = weighted_totals(w)
    exp_bf = (tot.bf + lg_bf * bf_k) / (tot.n + bf_k)
    out = pd.DataFrame({"game_pk": starts.game_pk, "pitcher_id": starts.pitcher_id})
    for t, s in RAW_COLS.items():
        out[f"marcel_{t}"] = exp_bf * (tot[s] + lg_rate[s] * rate_k) / (tot.bf + rate_k)
    return out


def with_marcel(f, m):
    return f.merge(m, on=["game_pk", "pitcher_id"], how="left")


best = None
for rate_k in [100, 200, 400, 800, 1600, 3200]:
    for bf_k in [0.5, 1, 2, 5, 10, 20]:
        v = with_marcel(val, marcel(rate_k, bf_k))
        score = np.mean([rmse(v[t], v[f"marcel_{t}"]) / v[t].std() for t in TARGETS])
        if best is None or score < best[0]:
            best = (score, rate_k, bf_k)
_, RATE_K, BF_K = best
print("marcel pseudo-counts chosen on 2025:", RATE_K, "batters faced,", BF_K, "starts")
m = marcel(RATE_K, BF_K)
tr_m, ev_m = with_marcel(train, m), {s: with_marcel(f, m) for s, f in EVAL.items()}
MARCEL = [f"marcel_{t}" for t in TARGETS]

# Marcel alone, then Marcel + home vs Marcel + home + lineup (ridge, alpha picked on 2025)
alphas = 10.0 ** np.arange(-2, 5.5, 0.5)


def ridge_pick(cols):
    best = {}
    for t in TARGETS:
        scores = [rmse(ev_m[2025][t], make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(tr_m[cols], tr_m[t])
                       .predict(ev_m[2025][cols])) for a in alphas]
        best[t] = alphas[int(np.argmin(scores))]
    return {t: make_pipeline(StandardScaler(), Ridge(alpha=best[t])).fit(tr_m[cols], tr_m[t]) for t in TARGETS}


marcel_only = ridge_pick(MARCEL + ["home"])
marcel_lineup = ridge_pick(MARCEL + ["home"] + LINEUP)
rows, mpreds = [], {}
for season, f in ev_m.items():
    a = np.column_stack([marcel_only[t].predict(f[MARCEL + ["home"]]) for t in TARGETS])
    b = np.column_stack([marcel_lineup[t].predict(f[MARCEL + ["home"] + LINEUP]) for t in TARGETS])
    raw_m = f[MARCEL].to_numpy()
    mpreds[season] = (a, b)
    g = boot_gain(f, a, b, "game_pk")
    for label, p in [("marcel", raw_m), ("marcel + home (ridge)", a), ("marcel + home + lineup (ridge)", b)]:
        rows.append({"season": season, "model": label, **{t: rmse(f[t], p[:, j]) for j, t in enumerate(TARGETS)}})
    rows.append({"season": season, "model": "lineup gain % over marcel",
                 **{t: pct_gain(f[t], a[:, j], b[:, j]) for j, t in enumerate(TARGETS)}})
    rows.append({"season": season, "model": "gain ci low", **{t: np.percentile(g[:, j], 2.5) for j, t in enumerate(TARGETS)}})
    rows.append({"season": season, "model": "gain ci high", **{t: np.percentile(g[:, j], 97.5) for j, t in enumerate(TARGETS)}})
mt = pd.DataFrame(rows).round(3)
mt.to_csv(OUT / "marcel_baseline.csv", index=False)
print(mt.to_string(), "\n")

# 5. outing length: predict batters faced, then events per batter faced (weighted by batters faced),
# and multiply. Also the direct model with an out-of-fold batters-faced prediction as a feature, and
# an oracle that is given the actual batters faced (diagnostic only, not available before the game)
ES = dict(num_leaves=15, learning_rate=0.03, n_estimators=2000, min_child_samples=50, subsample=0.8,
          subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)


def fit_es(X, y, Xv, yv, w=None, wv=None):
    m = lgb.LGBMRegressor(**ES)
    m.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], eval_sample_weight=None if wv is None else [wv],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return lgb.LGBMRegressor(**{**ES, "n_estimators": m.best_iteration_}).fit(X, y, sample_weight=w)


bf_model = fit_es(train[FEATURES], train.bf, val[FEATURES], val.bf)
rate_models = {t: fit_es(train[FEATURES], train[t] / train.bf, val[FEATURES], val[t] / val.bf, train.bf, val.bf)
               for t in TARGETS}

season_folds = train.season.values
oof_bf = np.zeros(len(train))
for s in TRAIN_SEASONS:
    tr_idx, te_idx = season_folds != s, season_folds == s
    oof_bf[te_idx] = lgb.LGBMRegressor(**{**ES, "n_estimators": bf_model.n_estimators}).fit(
        train.loc[tr_idx, FEATURES], train.bf[tr_idx]).predict(train.loc[te_idx, FEATURES])
tr_s = train[FEATURES].assign(pred_bf=oof_bf)
stack_models = {t: fit_es(tr_s, train[t], val[FEATURES].assign(pred_bf=bf_model.predict(val[FEATURES])), val[t])
                for t in TARGETS}
oracle = {t: fit_es(train[FEATURES].assign(bf_true=train.bf), train[t], val[FEATURES].assign(bf_true=val.bf), val[t])
          for t in TARGETS}

rows = []
for season, f in EVAL.items():
    X = f[FEATURES]
    pbf = bf_model.predict(X)
    out = {
        "lightgbm (direct)": preds["lightgbm", "combined"][season],
        "two-stage (bf x rate)": np.column_stack([pbf * rate_models[t].predict(X) for t in TARGETS]),
        "direct + predicted bf": np.column_stack([stack_models[t].predict(X.assign(pred_bf=pbf)) for t in TARGETS]),
        "oracle: actual bf known": np.column_stack([oracle[t].predict(X.assign(bf_true=f.bf)) for t in TARGETS]),
    }
    for label, p in out.items():
        rows.append({"season": season, "model": label,
                     **{f"{t}_rmse": rmse(f[t], p[:, j]) for j, t in enumerate(TARGETS)},
                     **{f"{t}_r2": r2(f[t], p[:, j]) for j, t in enumerate(TARGETS)}})
    rows.append({"season": season, "model": "batters faced model", "bf_rmse": rmse(f.bf, pbf), "bf_r2": r2(f.bf, pbf),
                 "bf_sd": f.bf.std()})
ol = pd.DataFrame(rows).round(3)
ol.to_csv(OUT / "outing_length.csv", index=False)
print(ol.to_string())

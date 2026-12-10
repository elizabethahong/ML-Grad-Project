"""Parameter-matched flat MLP and learning curves for Reviewer 3, Q1.

Reuses the code cells of Pitcher_Neural_Architectures.ipynb unchanged (data loading,
same-day freezing, BvP smoothing, scaling, models, fit_model), then trains:
  * reproduction runs of flat_mlp, aggregate_mlp, matchup_encoder (BvP 100, seeds 42-44)
  * flat MLPs shrunk to the matchup encoder's and the aggregate MLP's parameter counts
  * full 80-epoch runs without early stopping, for learning curves
Usage: python3 -I flat_mlp_matched.py REPO_DIR OUT_DIR
"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)

# Stub IPython.display so the notebook cells run as a script.
ipy = types.ModuleType("IPython")
ipy_display = types.ModuleType("IPython.display")
ipy_display.display = lambda *a, **k: None
ipy.display = ipy_display
sys.modules["IPython"], sys.modules["IPython.display"] = ipy, ipy_display

nb = json.load(open(REPO / "Pitcher_Neural_Architectures.ipynb"))
cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}

setup = cells[2].replace("PROJECT_ROOT = None", f"PROJECT_ROOT = {str(REPO)!r}")
setup = setup.replace("RUN_FINAL_TEST = (\n    False", "RUN_FINAL_TEST = (\n    True")
assert "RUN_FINAL_TEST = (\n    True" in setup
ns = {"__name__": "nb"}
for i in [2, 4, 6, 8, 10, 14, 18]:
    exec(setup if i == 2 else cells[i], ns)

torch, nn = ns["torch"], ns["nn"]
dense_layers, FlatMLP = ns["dense_layers"], ns["FlatMLP"]
PITCHER_DIM, BATTER_DIM = ns["PITCHER_DIM"], ns["BATTER_DIM"]
assert ns["BVP_SHRINK"] == 100  # selected strength in the saved notebook


class FlatMLPWidths(FlatMLP):
    """Flat MLP (all nine batters concatenated) with custom hidden widths."""

    def __init__(self, widths):
        nn.Module.__init__(self)
        self.aggregate = False
        self.network = dense_layers(PITCHER_DIM + 9 * BATTER_DIM, widths, 4)


CUSTOM = {"flat_mlp_46x32": [46, 32], "flat_mlp_30x32": [30, 32]}
original_make_model = ns["make_model"]


def make_model(name):
    if name in CUSTOM:
        return FlatMLPWidths(CUSTOM[name])
    return original_make_model(name)


ns["make_model"] = make_model  # fit_model looks this up in ns
NAMES = ["flat_mlp", "aggregate_mlp", "matchup_encoder", "flat_mlp_46x32", "flat_mlp_30x32"]
params = {n: sum(p.numel() for p in make_model(n).parameters()) for n in NAMES}
print("parameters:", params, flush=True)

inputs, Y = ns["inputs"], ns["Y"]
fit_model, model_predict, SEEDS, TARGETS = ns["fit_model"], ns["model_predict"], ns["SEEDS"], ns["TARGETS"]
print("splits:", {k: len(v) for k, v in Y.items()}, flush=True)


def scores(y, pred):
    err = pred - y
    return {
        **{f"{t}_rmse": float(np.sqrt((err[:, i] ** 2).mean())) for i, t in enumerate(TARGETS)},
        **{f"{t}_mae": float(np.abs(err[:, i]).mean()) for i, t in enumerate(TARGETS)},
        "avg_mae": float(np.abs(err).mean()),
    }


rows, runs = [], []
for name in NAMES:
    fitted = []
    for seed in SEEDS:
        model, summary, _ = fit_model(name, seed, inputs["train"], Y["train"],
                                      inputs["validation"], Y["validation"])
        fitted.append(model)
        runs.append(summary)
    for split in ["validation", "test"]:
        pred = np.mean([model_predict(m, inputs[split]) for m in fitted], axis=0)
        rows.append({"architecture": name, "split": split, "parameters": params[name],
                     "mean_best_epoch": float(np.mean([r["best_epoch"] for r in runs if r["architecture"] == name])),
                     **scores(Y[split], pred)})
    print(name, "done", flush=True)

pd.DataFrame(rows).to_csv(OUT / "flat_mlp_matched.csv", index=False)
pd.DataFrame(runs).to_csv(OUT / "flat_mlp_matched_runs.csv", index=False)

# Learning curves: same training, no early stopping, seed 42.
ns["PATIENCE"] = ns["MAX_EPOCHS"] + 1
curves = []
for name in NAMES:
    _, _, history = fit_model(name, SEEDS[0], inputs["train"], Y["train"],
                              inputs["validation"], Y["validation"])
    curves.extend(history)
    print(name, "curve done", flush=True)
pd.DataFrame(curves).to_csv(OUT / "learning_curves.csv", index=False)
print("all done")

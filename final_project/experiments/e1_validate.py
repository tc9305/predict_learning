"""Train/validation stage: X2, X3 and hyperparameter selection. Never touches the test set.

Run from final_project/:  ..\\.venv\\Scripts\\python -m experiments.e1_validate
Output: results/e1_validate.txt, results/e1_val_grid.csv, results/e1_x2_ridge.csv,
        results/e1_x3_knn.csv, results/e1_x3_tree.csv, results/frozen_config.json,
        figures/fig3_x2_ridge.png, figures/fig4_x3_complexity.png
"""
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from src.data import ROOT, MASTER, load_master, sha256
from src.features import SCENARIOS
from src.models import (GRIDS, TREE_DEPTHS, boundary_extension, eligible, fit_predict,
                        frozen_train, val_rows, mae, rmse, signed)
from src.plotstyle import plt, SERIES, INK2

RES = ROOT / "results"
FIG = ROOT / "figures"
lines = []
p = lines.append


def fmt(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def grid_search(model, scen, train, val, candidates):
    rows = []
    cols = SCENARIOS[scen]
    for params in candidates:
        pv, _, _, fit_s, _ = fit_predict(model, params, cols, train, val, seed=42)
        rows.append({"model": model, "scenario": scen, "params": json.dumps(params),
                     "val_MAE": mae(val.y, pv), "val_RMSE": rmse(val.y, pv), "fit_seconds": fit_s})
    return rows


def main():
    d = eligible(load_master())
    train, val = frozen_train(d), val_rows(d)
    assert (len(train), len(val)) == (4152, 720)
    assert train.timestamp.max() < val.timestamp.min()

    # ---------------- naive baselines on validation
    p("== Naive baselines, validation (June) MAE / RMSE")
    naive_val = {}
    for lag in ("lag_1", "lag_24", "lag_168"):
        naive_val[lag] = mae(val.y, val[lag])
        p(f"{lag:8s} MAE {naive_val[lag]:8.2f}  RMSE {rmse(val.y, val[lag]):8.2f}")
    best_naive = min(naive_val, key=naive_val.get)
    p(f"best naive on validation: {best_naive}")

    # ---------------- hyperparameter selection, 3 models x 3 scenarios
    all_rows, selected, extended = [], {}, {}
    for model in ("Ridge", "KNN", "RF"):
        for scen in ("E1", "E2", "E3"):
            rows = grid_search(model, scen, train, val, GRIDS[model])
            best = min(rows, key=lambda r: r["val_MAE"])
            extra = boundary_extension(model, json.loads(best["params"]))
            if extra:
                rows += grid_search(model, scen, train, val, extra)
                extended[f"{model}/{scen}"] = [fmt(e) for e in extra]
                best = min(rows, key=lambda r: r["val_MAE"])
            all_rows += rows
            selected[f"{model}/{scen}"] = {"params": json.loads(best["params"]),
                                           "val_MAE": best["val_MAE"], "val_RMSE": best["val_RMSE"]}
    grid = pd.DataFrame(all_rows)
    grid.to_csv(RES / "e1_val_grid.csv", index=False)

    p("\n== Selected hyperparameters (validation MAE, seed 42 for RF)")
    for key, s in selected.items():
        p(f"{key:9s} {fmt(s['params']):40s} val MAE {s['val_MAE']:8.2f}  RMSE {s['val_RMSE']:8.2f}")
    p("boundary extensions used: " + (json.dumps(extended) if extended else "none"))

    best_e2 = min(("Ridge", "KNN", "RF"), key=lambda m: selected[f"{m}/E2"]["val_MAE"])
    p(f"best E2 model on validation: {best_e2}")

    # ---------------- X2: Ridge alpha curve on E2
    cols = SCENARIOS["E2"]
    alphas = [json.loads(r)["alpha"] for r in grid[(grid.model == "Ridge") & (grid.scenario == "E2")].params]
    x2 = []
    for a in sorted(alphas):
        pv, _, pipe, _, _ = fit_predict("Ridge", {"alpha": a}, cols, train, val)
        pt, raw_t, _, _, _ = fit_predict("Ridge", {"alpha": a}, cols, train, train)
        x2.append({"alpha": a, "train_MAE": mae(train.y, pt), "train_RMSE": rmse(train.y, pt),
                   "train_MSE_unclipped": float(np.mean((train.y - raw_t) ** 2)),
                   "val_MAE": mae(val.y, pv), "val_RMSE": rmse(val.y, pv),
                   "coef_L2": float(np.linalg.norm(pipe.named_steps["model"].coef_))})
    x2 = pd.DataFrame(x2)
    x2.to_csv(RES / "e1_x2_ridge.csv", index=False)
    p("\n== X2 Ridge on E2 (train = Dec 8 - May 31, validation = June)")
    p(x2.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # ---------------- X3: KNN k curve and single decision tree depth curve on E2
    x3k = []
    ks = sorted({json.loads(r)["n_neighbors"] for r in grid[(grid.model == "KNN") & (grid.scenario == "E2")].params})
    for k in ks:
        pv, *_ = fit_predict("KNN", {"n_neighbors": k}, cols, train, val)
        pt, *_ = fit_predict("KNN", {"n_neighbors": k}, cols, train, train)
        x3k.append({"k": k, "train_MAE": mae(train.y, pt), "train_RMSE": rmse(train.y, pt),
                    "val_MAE": mae(val.y, pv), "val_RMSE": rmse(val.y, pv)})
    x3k = pd.DataFrame(x3k)
    x3k.to_csv(RES / "e1_x3_knn.csv", index=False)
    p("\n== X3 KNN on E2 (training error is resubstitution: each point is its own neighbour)")
    p(x3k.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    x3t = []
    for dep in TREE_DEPTHS:
        pv, _, pipe, _, _ = fit_predict("Tree", {"max_depth": dep}, cols, train, val)
        pt, *_ = fit_predict("Tree", {"max_depth": dep}, cols, train, train)
        tree = pipe.named_steps["model"]
        x3t.append({"max_depth": "None" if dep is None else dep, "actual_depth": tree.get_depth(),
                    "leaves": tree.get_n_leaves(),
                    "train_MAE": mae(train.y, pt), "train_RMSE": rmse(train.y, pt),
                    "val_MAE": mae(val.y, pv), "val_RMSE": rmse(val.y, pv)})
    x3t = pd.DataFrame(x3t)
    x3t.to_csv(RES / "e1_x3_tree.csv", index=False)
    p("\n== X3 single decision tree on E2 (seed 42)")
    p(x3t.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # ---------------- dev check behind H2 (uses only Dec-Jun data, i.e. no test rows)
    rf = selected["RF/E2"]["params"]
    winter = d[(d.timestamp >= "2017-12-08") & (d.timestamp < "2018-03-01")]
    pw, *_ = fit_predict("RF", rf, cols, winter, val)
    pm, *_ = fit_predict("RF", rf, cols, train, val)
    p("\n== Dev check for H2 (RF, E2, selected params, seed 42, predicting June)")
    p(f"train Dec 8 - Feb 28 (winter only, n={len(winter)}): June MAE {mae(val.y, pw):.1f}, "
      f"signed error {signed(val.y, pw):+.1f}")
    p(f"train Dec 8 - May 31 (n={len(train)}): June MAE {mae(val.y, pm):.1f}, "
      f"signed error {signed(val.y, pm):+.1f}")
    p("(the plan quotes 656 and 172 from an earlier run whose exact settings are not in the repo)")

    # ---------------- freeze
    config = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "master_csv_sha256": sha256(MASTER),
        "selected": selected,
        "boundary_extensions": extended,
        "best_E2_model": best_e2,
        "best_naive": best_naive,
        "rf_seeds": [42, 43, 44],
    }
    (RES / "frozen_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    p(f"\nwrote frozen_config.json at {config['frozen_at']}")

    text = "\n".join(lines)
    (RES / "e1_validate.txt").write_text(text, encoding="utf-8")
    sys.stdout.write(text + "\n")
    make_figures(x2, x3k, x3t, selected)


def make_figures(x2, x3k, x3t, selected):
    # ---------------- Figure 3: X2
    fig, ax = plt.subplots(figsize=(6, 3.4))
    la = np.log10(x2.alpha)
    ax.plot(la, x2.train_RMSE, color=SERIES[0], marker="o", label="Train RMSE")
    ax.plot(la, x2.val_RMSE, color=SERIES[1], marker="o", label="Validation RMSE")
    sel = np.log10(selected["Ridge/E2"]["params"]["alpha"])
    ax.axvline(sel, color=INK2, lw=1, ls="--")
    ax.text(sel, ax.get_ylim()[1], " selected by val MAE", color=INK2, fontsize=8, va="top")
    ax.set_xlabel("log10(alpha)")
    ax.set_ylabel("RMSE (rentals per hour)")
    ax.set_title("X2: Ridge regularization, E2", loc="left")
    ax.legend(loc="center left")
    fig.savefig(FIG / "fig3_x2_ridge.png")
    plt.close(fig)

    # ---------------- Figure 4: X3, two panels
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    a1.plot(x3k.k, x3k.train_RMSE, color=SERIES[0], marker="o", label="Train RMSE")
    a1.plot(x3k.k, x3k.val_RMSE, color=SERIES[1], marker="o", label="Validation RMSE")
    a1.set_xscale("log")
    a1.set_xticks(x3k.k, [str(k) for k in x3k.k])
    a1.minorticks_off()
    a1.axvline(selected["KNN/E2"]["params"]["n_neighbors"], color=INK2, lw=1, ls="--")
    a1.set_xlabel("k (log scale; small k = more flexible)")
    a1.set_ylabel("RMSE (rentals per hour)")
    a1.set_title("X3: KNN, E2", loc="left")
    a1.text(selected["KNN/E2"]["params"]["n_neighbors"], 20, " selected", color=INK2, fontsize=8)
    a1.legend(loc="upper left")
    xpos = range(len(x3t))
    a2.plot(xpos, x3t.train_RMSE, color=SERIES[0], marker="o", label="Train RMSE")
    a2.plot(xpos, x3t.val_RMSE, color=SERIES[1], marker="o", label="Validation RMSE")
    a2.set_xticks(list(xpos), [str(v) for v in x3t.max_depth])
    a2.set_xlabel("max_depth (larger = more flexible)")
    a2.set_title("X3: single decision tree, E2", loc="left")
    fig.savefig(FIG / "fig4_x3_complexity.png")
    plt.close(fig)


if __name__ == "__main__":
    if "--figures-only" in sys.argv:
        # redraw from saved CSVs without re-selecting or re-freezing anything
        cfg = json.loads((RES / "frozen_config.json").read_text(encoding="utf-8"))
        x3t = pd.read_csv(RES / "e1_x3_tree.csv", dtype={"max_depth": str}, keep_default_na=False)
        make_figures(pd.read_csv(RES / "e1_x2_ridge.csv"), pd.read_csv(RES / "e1_x3_knn.csv"),
                     x3t, cfg["selected"])
    else:
        main()

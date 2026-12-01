"""HW3 Problem 3 checks.

Run from HW3/:  ..\\.venv\\Scripts\\python -m practice.p3_checks      (about 10 minutes, 5 processes)

Check 1: RBF over 20 independent training sets (data seeds 0..19, seed 0 = data/sine2_train.csv).
Check 2: sensitivity to the random start on the main training set:
         RBF with GLA seeds 0..9 versus MLP with 10 random initial weights.
Check 3: MLP over the same 20 training sets.
Saves every risk to p3_risks_20sets.csv and draws p3_risk_vs_m.png (median and 10th-90th percentile band).
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from practice.p3_mine import (HIDDEN_UNITS, N_RESTARTS, load_or_make_data, make_data, risk,
                              train_mlp, train_rbf)

N_SETS = 20


def summarize(name, risks, best):
    print(f"{'m':>3s} {'median risk':>12s} {'p90 risk':>10s} {'max risk':>10s}")
    for m in HIDDEN_UNITS:
        v = np.array(risks[m])
        print(f"{m:3d} {np.median(v):12.4f} {np.percentile(v, 90):10.4f} {v.max():10.4f}")
    print(f"lowest-risk m per training set ({name}):", dict(sorted(Counter(best).items())))


def plot_risk_vs_m(rbf, mlp, path):
    """Median risk over the training sets with a 10th-90th percentile band, log scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = np.array(HIDDEN_UNITS)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, risks, color in [("RBF", rbf, "#257de0"), ("MLP", mlp, "#f47230")]:
        v = np.array([risks[m] for m in HIDDEN_UNITS])               # len(m) x N_SETS
        med = np.median(v, axis=1)
        lo, hi = np.percentile(v, 10, axis=1), np.percentile(v, 90, axis=1)
        ax.fill_between(ms, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(ms, med, color=color, linewidth=2, marker="o", markersize=6, label=f"{name} (median)")
        ax.text(ms[-1] + 0.6, med[-1], name, color="#1a1a1a", va="center", fontsize=10)
    ax.set_yscale("log")
    ax.set_xticks(ms)
    ax.set_xlim(1, 28)
    ax.set_xlabel("number of hidden units m")
    ax.set_ylabel("prediction risk (log scale)")
    ax.set_title(f"Risk over {N_SETS} training sets (n = 30): median and 10th-90th percentile",
                 fontsize=10)
    ax.grid(color="#e6e6e6", linewidth=0.6, which="major")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def mlp_risks_for_set(ds):
    x, y = make_data(seed=ds)
    return {m: risk(train_mlp(x, y, m)["predict"]) for m in HIDDEN_UNITS}


if __name__ == "__main__":
    # ---------- Check 1: RBF over 20 training sets ----------
    risks, best = {m: [] for m in HIDDEN_UNITS}, []
    rbf_risks = risks
    for ds in range(N_SETS):
        x, y = make_data(seed=ds)
        r = {m: risk(train_rbf(x, y, m)["predict"]) for m in HIDDEN_UNITS}
        for m in HIDDEN_UNITS:
            risks[m].append(r[m])
        best.append(min(r, key=r.get))
    print(f"Check 1: (a) RBF network, {N_SETS} training sets of n = 30")
    summarize("RBF", risks, best)

    # ---------- Check 2: sensitivity to the random start (main training set) ----------
    x, y = load_or_make_data()
    print(f"\nCheck 2: risk over {N_RESTARTS} random starts on the main training set (min / median / max)")
    print(f"{'m':>3s} {'RBF (GLA seeds)':>28s} {'MLP (initial weights)':>28s}")
    for m in HIDDEN_UNITS:
        rbf_r = np.array([risk(train_rbf(x, y, m, seed=s)["predict"]) for s in range(N_RESTARTS)])
        mlp_r = train_mlp(x, y, m)["risk_runs"]
        print(f"{m:3d} {rbf_r.min():8.4f} / {np.median(rbf_r):.4f} / {rbf_r.max():8.4f}"
              f" {mlp_r.min():8.4f} / {np.median(mlp_r):.4f} / {mlp_r.max():8.4f}")

    # ---------- Check 3: MLP over 20 training sets ----------
    with ProcessPoolExecutor(max_workers=5) as pool:
        per_set = list(pool.map(mlp_risks_for_set, range(N_SETS)))
    risks = {m: [r[m] for r in per_set] for m in HIDDEN_UNITS}
    best = [min(r, key=r.get) for r in per_set]
    print(f"\nCheck 3: (b) MLP network, {N_SETS} training sets of n = 30")
    summarize("MLP", risks, best)
    mlp_risks = risks

    # ---------- save all risks and draw the comparison figure ----------
    with open("practice/p3_risks_20sets.csv", "w") as f:
        f.write("data_seed,m,rbf_risk,mlp_risk\n")
        for ds in range(N_SETS):
            for m in HIDDEN_UNITS:
                f.write(f"{ds},{m},{rbf_risks[m][ds]:.6g},{mlp_risks[m][ds]:.6g}\n")
    worst = max(range(N_SETS), key=lambda ds: mlp_risks[5][ds])
    print(f"\nMLP worst training set at m = 5: data seed {worst}, risk by m: "
          + ", ".join(f"{mlp_risks[m][worst]:.4f}" for m in HIDDEN_UNITS))
    plot_risk_vs_m(rbf_risks, mlp_risks, "practice/p3_risk_vs_m.png")
    print("saved practice/p3_risks_20sets.csv and practice/p3_risk_vs_m.png")

"""Exploratory follow-ups, written AFTER the test results were seen (not preregistered).

They answer three questions the main results leave open:
  A. Is Ridge weak because of the model or because of the hour encoding?
     (one sin/cos pair cannot draw the two commuting peaks)
  B. Is lag_1 a fair naive baseline? Add a seasonal-difference naive:
     y_hat = lag_1 + (lag_24 - lag_25)  ("now, plus how yesterday changed over the same hour")
  C. Which weather column makes E2 worse than E1? Add one previous-hour weather
     column at a time to E1, and drop temp_prev from E2.
Plus two descriptive checks on saved predictions:
  D. RF E2 signed error by target-hour temperature band (frozen vs expanding).
  E. November signed error by training scheme.

The main test-set results and hypotheses in RESULTS.md are unchanged. The Ridge alpha
for the new encodings is chosen on the June validation set only, as in e1_validate.

Run from final_project/:  ..\\.venv\\Scripts\\python -m experiments.e4_exploratory
Output: results/e4_exploratory.txt, results/e4_*.csv, figures/fig7_temp_bias.png
"""
import json

import numpy as np
import pandas as pd

from src.data import ROOT, load_master
from src.features import SCENARIOS, W_PREV
from src.models import GRIDS, eligible, fit_predict, frozen_train, mae, signed, test_rows, val_rows
from src.plotstyle import plt, SERIES, INK, INK2
from experiments.e2_test import boot_diff, run_scheme, seeds_for

RES, FIG = ROOT / "results", ROOT / "figures"
SCHEMES = ("frozen", "expanding", "sliding")
lines = []
p = lines.append


def ci_txt(lo, hi):
    return f"[{lo:+.1f}, {hi:+.1f}]"


def mean_abs_err(d, model, params, cols, scheme, n_fixed):
    """Row-wise absolute error averaged over seeds, plus seed-mean MAE and signed error."""
    errs, maes, sgn = [], [], []
    for seed in seeds_for(model):
        r = run_scheme(d, model, params, cols, scheme, seed, n_fixed)
        errs.append((r.y_true - r.y_pred).abs().values)
        maes.append(mae(r.y_true, r.y_pred))
        sgn.append(signed(r.y_true, r.y_pred))
    return np.mean(errs, axis=0), float(np.mean(maes)), float(np.mean(sgn))


def main():
    cfg = json.loads((RES / "frozen_config.json").read_text(encoding="utf-8"))
    params = {k: v["params"] for k, v in cfg["selected"].items()}
    full = load_master().sort_values("timestamp").reset_index(drop=True)
    full["lag_25"] = full["y"].shift(25)
    hours = [f"hour_{h}" for h in range(24)]
    hours_we = [f"hour_{h}_we" for h in range(24)]
    for h in range(24):
        full[f"hour_{h}"] = (full["Hour"] == h).astype(int)
    full["weekend"] = (full["weekday"] >= 5).astype(int)
    for h in range(24):
        full[f"hour_{h}_we"] = full[f"hour_{h}"] * full["weekend"]

    d = eligible(full)
    tr, va, te = frozen_train(d), val_rows(d), test_rows(d)
    n_fixed = len(tr)
    ts = te.timestamp
    assert len(te) == 3425 and te.lag_25.notna().all()

    p("Exploratory analyses, run after the test results were seen. Not preregistered.")
    p("Intervals: paired 7-day block bootstrap, 1,000 resamples, seed 0 (same as e2_test).")

    # ------------------------------------------------------------ B. naive baselines
    naive = {
        "lag_1": te.lag_1.values,
        "lag_1 + (lag_24 - lag_25)": np.maximum(te.lag_1 + te.lag_24 - te.lag_25, 0).values,
    }
    rows = [{"baseline": k, "MAE": mae(te.y, v), "signed": signed(te.y, v)} for k, v in naive.items()]
    B = pd.DataFrame(rows)
    B.to_csv(RES / "e4_naive.csv", index=False)
    p("\n== B. Naive baselines on the test period")
    p(B.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    seas_err = np.abs(te.y.values - naive["lag_1 + (lag_24 - lag_25)"])

    # ------------------------------------------------------------ A. Ridge hour encodings
    variants = {
        "E2 (sin/cos hour)": SCENARIOS["E2"],
        "E2 + hour one-hot": SCENARIOS["E2"] + hours,
        "E2 + hour one-hot + hour x weekend": SCENARIOS["E2"] + hours + hours_we + ["weekend"],
    }
    rows, err_A = [], {}
    for name, cols in variants.items():
        if name.startswith("E2 (sin"):
            best = params["Ridge/E2"]
        else:
            grid = [(g, mae(va.y, fit_predict("Ridge", g, cols, tr, va)[0])) for g in GRIDS["Ridge"]]
            best = min(grid, key=lambda x: x[1])[0]
            # same rule as models.boundary_extension: alpha 1e-4 is already ~OLS, only 1e5 needs extending
            assert best["alpha"] != GRIDS["Ridge"][-1]["alpha"], f"alpha at upper grid edge for {name}"
        val_mae = mae(va.y, fit_predict("Ridge", best, cols, tr, va)[0])
        for scheme in SCHEMES:
            e, m, s = mean_abs_err(d, "Ridge", best, cols, scheme, n_fixed)
            err_A[(name, scheme)] = e
            lo, hi = boot_diff(e, seas_err, ts, 7)
            rows.append({"variant": name, "alpha": best["alpha"], "val_MAE": val_mae, "scheme": scheme,
                         "MAE": m, "signed": s, "vs_seasonal_naive": m - seas_err.mean(),
                         "ci7_lo": lo, "ci7_hi": hi})
    A = pd.DataFrame(rows)
    base, best_v = "E2 (sin/cos hour)", "E2 + hour one-hot + hour x weekend"
    gain = {sc: (err_A[(base, sc)].mean() - err_A[(best_v, sc)].mean(),
                 *boot_diff(err_A[(base, sc)], err_A[(best_v, sc)], ts, 7)) for sc in SCHEMES}
    A.to_csv(RES / "e4_ridge_hour.csv", index=False)
    p("\n== A. Ridge with richer hour encodings (alpha re-chosen on June validation MAE)")
    p("vs_seasonal_naive = MAE(Ridge variant) - MAE(seasonal naive); negative = Ridge better")
    p(A.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    for sc, (g, lo, hi) in gain.items():
        p(f"MAE(sin/cos) - MAE(one-hot + hour x weekend), {sc}: {g:+.1f} {ci_txt(lo, hi)}")

    # ------------------------------------------------------------ RF vs seasonal naive
    p("\n== RF E2 vs seasonal naive: MAE(seasonal naive) - MAE(RF E2); positive = RF better")
    rf_err = {}
    for sc in SCHEMES:
        e, m, _ = mean_abs_err(d, "RF", params["RF/E2"], SCENARIOS["E2"], sc, n_fixed)
        rf_err[sc] = e
        lo, hi = boot_diff(seas_err, e, ts, 7)
        p(f"RF E2 {sc:9s}: MAE {m:.1f}; seasonal naive {seas_err.mean():.1f}; "
          f"diff {seas_err.mean() - m:+.1f} {ci_txt(lo, hi)}")

    # ------------------------------------------------------------ C. single weather columns
    e1 = SCENARIOS["E1"]
    wvars = {"E1 (no weather)": e1}
    wvars.update({f"E1 + {w}": e1 + [w] for w in W_PREV})
    wvars["E2 - temp_prev"] = e1 + [w for w in W_PREV if w != "temp_prev"]
    wvars["E2 (all weather)"] = SCENARIOS["E2"]
    rows = []
    for model in ("Ridge", "RF"):
        prm = params[f"{model}/E2"]
        for scheme in ("frozen", "expanding"):
            ref, _, _ = mean_abs_err(d, model, prm, e1, scheme, n_fixed)
            for name, cols in wvars.items():
                e, m, s = (ref, ref.mean(), np.nan) if name == "E1 (no weather)" else \
                    mean_abs_err(d, model, prm, cols, scheme, n_fixed)
                lo, hi = (np.nan, np.nan) if name == "E1 (no weather)" else boot_diff(e, ref, ts, 7)
                rows.append({"model": model, "scheme": scheme, "variant": name, "MAE": m,
                             "dMAE_vs_E1": m - ref.mean(), "ci7_lo": lo, "ci7_hi": hi})
    C = pd.DataFrame(rows)
    C.to_csv(RES / "e4_weather_single.csv", index=False)
    p("\n== C. One weather column at a time (Full-E2 hyperparameters; dMAE = MAE(variant) - MAE(E1), "
      "positive = the column hurts)")
    p(C.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ------------------------------------------------------------ D. temperature bands (saved predictions)
    P = pd.read_csv(RES / "predictions_test.csv.gz", parse_dates=["timestamp"])
    P = P[(P.experiment == "X1X6") & (P.model == "RF") & (P.scenario == "E2")]
    P = (P.groupby(["scheme", "timestamp"], as_index=False)
          .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")))
    P = P.merge(te[["timestamp", "temp", "month"]], on="timestamp")
    tmax = tr.temp.max()
    bins = [-np.inf, 5, 10, 15, 20, 25, tmax, np.inf]
    labels = ["<5", "5-10", "10-15", "15-20", "20-25", f"25-{tmax}", f">{tmax}"]
    P["temp_band"] = pd.cut(P.temp, bins=bins, labels=labels)
    P["err"] = P.y_pred - P.y_true
    D = (P.groupby(["scheme", "temp_band"], observed=True)
          .agg(n=("err", "size"), mean_y=("y_true", "mean"), signed=("err", "mean"),
               MAE=("err", lambda x: x.abs().mean())).reset_index())
    D.to_csv(RES / "e4_temp_bins.csv", index=False)
    p(f"\n== D. RF E2 (seed-mean prediction) by target-hour temperature band; training max {tmax} C")
    p(D.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(labels))
    for i, (sc, c) in enumerate(zip(SCHEMES, SERIES)):
        s = D[D.scheme == sc].set_index("temp_band").reindex(labels)
        ax.bar(x + (i - 1) * 0.27, s.signed.values, width=0.27, color=c, label=sc)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Target-hour temperature (C)")
    ax.set_ylabel("Mean signed error (pred - actual)")
    ax.set_title("RF E2: bias by temperature band, test period (exploratory)", loc="left", color=INK)
    ax.legend(loc="upper left")
    fig.savefig(FIG / "fig7_temp_bias.png")
    plt.close(fig)

    # ------------------------------------------------------------ E. November by scheme
    nov = P[P.month == 11].groupby("scheme").agg(MAE=("err", lambda x: x.abs().mean()), signed=("err", "mean"))
    nov.to_csv(RES / "e4_november.csv")
    p("\n== E. RF E2 November (seed-mean prediction) by scheme")
    p(nov.to_string(float_format=lambda v: f"{v:.1f}"))

    text = "\n".join(lines)
    (RES / "e4_exploratory.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

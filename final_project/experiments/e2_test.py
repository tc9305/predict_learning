"""Test stage, run once after PREREGISTRATION.md and frozen_config.json are fixed.

X1 (model comparison), X6 (frozen / expanding / sliding), X4 (ablation), X5 (slices),
and the paired block bootstrap for every difference listed in PREREGISTRATION.md.

Run from final_project/:  ..\\.venv\\Scripts\\python -m experiments.e2_test
Output: results/e2_test.txt, results/e2_*.csv, results/predictions_test.csv.gz,
        figures/fig5_x6_monthly.png, figures/fig6_week_july.png
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ROOT, MASTER, TEST_MONTHS, load_master, sha256, sha256_variants
from src.features import SCENARIOS, ABLATIONS
from src.models import (RF_SEEDS, eligible, fit_predict, frozen_train, test_rows,
                        train_window, mae, rmse, signed)
from src.plotstyle import plt, SERIES, INK, INK2

RES, FIG = ROOT / "results", ROOT / "figures"
PREREG = ROOT / "PREREGISTRATION.md"
CONFIG = RES / "frozen_config.json"
MODELS, SCENS, SCHEMES = ("Ridge", "KNN", "RF"), ("E1", "E2", "E3"), ("frozen", "expanding", "sliding")
N_BOOT, BLOCK_DAYS = 1000, 7
lines = []
p = lines.append


# ------------------------------------------------------------------ predictions
def seeds_for(model):
    return RF_SEEDS if model == "RF" else [42]


def run_scheme(d, model, params, cols, scheme, seed, n_fixed, sizes=None):
    """Predict every test hour under one training scheme. Returns a DataFrame."""
    te = test_rows(d)
    out = []
    if scheme == "frozen":
        pv, *_ = fit_predict(model, params, cols, frozen_train(d), te, seed)
        out.append(pd.DataFrame({"timestamp": te.timestamp.values, "y_true": te.y.values, "y_pred": pv}))
    else:
        for m in TEST_MONTHS:
            tr = train_window(d, scheme, m, n_fixed)
            tgt = te[te.timestamp.dt.month == m]
            assert tr.timestamp.max() < tgt.timestamp.min()
            if sizes is not None:
                sizes[(scheme, m)] = (len(tr), str(tr.timestamp.min()), str(tr.timestamp.max()))
            pv, *_ = fit_predict(model, params, cols, tr, tgt, seed)
            out.append(pd.DataFrame({"timestamp": tgt.timestamp.values, "y_true": tgt.y.values, "y_pred": pv}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ bootstrap
def day_index(ts):
    return (pd.to_datetime(ts).dt.normalize() - pd.Timestamp("2018-07-01")).dt.days.values


def boot_diff(err_a, err_b, ts, block_days, n_boot=N_BOOT, seed=0):
    """Paired block bootstrap of MAE(a) - MAE(b); err_* are row-wise absolute errors."""
    day = day_index(ts)
    n_days = 153
    block = day // block_days
    n_blocks = int(np.ceil(n_days / block_days))
    sa = np.bincount(block, weights=err_a, minlength=n_blocks)
    sb = np.bincount(block, weights=err_b, minlength=n_blocks)
    n = np.bincount(block, minlength=n_blocks).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    diffs = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ------------------------------------------------------------------ main
def main():
    assert PREREG.exists() and CONFIG.exists(), "freeze PREREGISTRATION.md and frozen_config.json first"
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert cfg["master_csv_sha256"] in sha256_variants(MASTER), "master.csv changed after freezing"
    started = datetime.now().isoformat(timespec="seconds")
    p(f"test run started {started}")
    p(f"PREREGISTRATION.md sha256 {sha256(PREREG)} (modified "
      f"{datetime.fromtimestamp(PREREG.stat().st_mtime).isoformat(timespec='seconds')})")
    p(f"frozen_config.json sha256 {sha256(CONFIG)} (frozen_at {cfg['frozen_at']})")

    d = eligible(load_master())
    te = test_rows(d)
    n_fixed = len(frozen_train(d))
    assert len(te) == 3425 and n_fixed == 4152
    params = {k: v["params"] for k, v in cfg["selected"].items()}

    preds = []          # long table of every prediction
    def add(df, **tags):
        preds.append(df.assign(**tags))

    for lag in ("lag_1", "lag_24", "lag_168"):
        add(pd.DataFrame({"timestamp": te.timestamp.values, "y_true": te.y.values, "y_pred": te[lag].values}),
            experiment="X1", model=f"naive_{lag}", scenario="-", scheme="-", seed=0)

    sizes = {}
    for model in MODELS:
        for scen in SCENS:
            for scheme in SCHEMES:
                for seed in seeds_for(model):
                    df = run_scheme(d, model, params[f"{model}/{scen}"], SCENARIOS[scen], scheme, seed,
                                    n_fixed, sizes if (model, scen, seed) == ("Ridge", "E1", 42) else None)
                    add(df, experiment="X1X6", model=model, scenario=scen, scheme=scheme, seed=seed)
        print("done", model, flush=True)

    for model in ("Ridge", "RF"):
        for abl, cols in ABLATIONS.items():
            if abl == "Full E2":
                continue
            for seed in seeds_for(model):
                df = run_scheme(d, model, params[f"{model}/E2"], cols, "frozen", seed, n_fixed)
                add(df, experiment="X4", model=model, scenario=abl, scheme="frozen", seed=seed)
    print("done X4", flush=True)

    P = pd.concat(preds, ignore_index=True)
    P["abs_err"] = (P.y_true - P.y_pred).abs()
    P.to_csv(RES / "predictions_test.csv.gz", index=False)

    p("\n== Training windows for monthly retraining (rows, first and last training timestamp)")
    for (scheme, m), (n, a, b) in sorted(sizes.items()):
        p(f"{scheme:9s} month {m:2d}: n={n:5d}  {a} .. {b}")

    # mean absolute error per row averaged over seeds -> used for bootstrap and slices
    key = ["experiment", "model", "scenario", "scheme"]
    E = (P.groupby(key + ["timestamp"], as_index=False)
          .agg(y_true=("y_true", "first"), abs_err=("abs_err", "mean"))
          .sort_values(key + ["timestamp"]))

    def err_series(experiment, model, scen, scheme):
        sub = E[(E.experiment == experiment) & (E.model == model) & (E.scenario == scen) & (E.scheme == scheme)]
        assert len(sub) == 3425 and (sub.timestamp.values == te.timestamp.values).all()
        return sub.abs_err.values

    ts = te.timestamp
    def diff_row(label, a, b):
        point = a.mean() - b.mean()
        lo7, hi7 = boot_diff(a, b, ts, 7)
        lo1, hi1 = boot_diff(a, b, ts, 1)
        return {"comparison": label, "diff": point, "ci7_lo": lo7, "ci7_hi": hi7, "ci1_lo": lo1, "ci1_hi": hi1}

    # ---------------- T1: overall metrics per seed, then mean +- sd over seeds
    naive1 = mae(te.y, te.lag_1)
    ybar = te.y.mean()
    per_seed = (P.groupby(key + ["seed"])
                 .apply(lambda g: pd.Series({"MAE": mae(g.y_true, g.y_pred), "RMSE": rmse(g.y_true, g.y_pred),
                                             "signed": signed(g.y_true, g.y_pred)}), include_groups=False)
                 .reset_index())
    T1 = (per_seed.groupby(key).agg(MAE=("MAE", "mean"), MAE_sd=("MAE", "std"), RMSE=("RMSE", "mean"),
                                     RMSE_sd=("RMSE", "std"), signed=("signed", "mean"), n_seeds=("seed", "size"))
          .reset_index())
    T1["rel_MAE"] = T1.MAE / ybar
    T1["ratio_lag1"] = T1.MAE / naive1
    T1.to_csv(RES / "e2_T1_overall.csv", index=False)
    p(f"\n== T1 overall test metrics (n=3425, mean rentals {ybar:.1f}; lag_1 naive MAE {naive1:.2f})")
    show = T1[T1.experiment.isin(["X1", "X1X6"])].copy()
    p(show.drop(columns="experiment").to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ---------------- monthly metrics
    P["month"] = P.timestamp.dt.month
    mon_seed = (P.groupby(key + ["seed", "month"])
                 .apply(lambda g: pd.Series({"MAE": mae(g.y_true, g.y_pred), "signed": signed(g.y_true, g.y_pred),
                                             "mean_y": g.y_true.mean(), "n": len(g)}), include_groups=False)
                 .reset_index())
    M = (mon_seed.groupby(key + ["month"]).agg(MAE=("MAE", "mean"), signed=("signed", "mean"),
                                              mean_y=("mean_y", "first"), n=("n", "first")).reset_index())
    M["rel_MAE"] = M.MAE / M.mean_y
    M.to_csv(RES / "e2_monthly.csv", index=False)
    p("\n== Monthly relative MAE (MAE / month mean rentals), X1/X6 models and naive")
    piv = M[M.experiment.isin(["X1", "X1X6"])].pivot_table(index=["model", "scenario", "scheme"],
                                                          columns="month", values="rel_MAE")
    p(piv.to_string(float_format=lambda v: f"{v:.3f}"))
    p("\nMonthly MAE (raw):")
    piv2 = M[M.experiment.isin(["X1", "X1X6"])].pivot_table(index=["model", "scenario", "scheme"],
                                                           columns="month", values="MAE")
    p(piv2.to_string(float_format=lambda v: f"{v:.1f}"))

    # ---------------- T2: differences with bootstrap intervals
    rows = []
    for model in MODELS:
        for scheme in SCHEMES:
            e1, e2, e3 = (err_series("X1X6", model, s, scheme) for s in SCENS)
            rows.append({"model": model, "group": "Gain_weather", "setting": scheme,
                         **diff_row("MAE(E1)-MAE(E2)", e1, e2)})
            rows.append({"model": model, "group": "Gap_oracle", "setting": scheme,
                         **diff_row("MAE(E2)-MAE(E3)", e2, e3)})
        for scen in SCENS:
            fr, ex, sl = (err_series("X1X6", model, scen, s) for s in SCHEMES)
            rows.append({"model": model, "group": "Drift_total", "setting": scen,
                         **diff_row("MAE(frozen)-MAE(expanding)", fr, ex)})
            rows.append({"model": model, "group": "Drift_recency", "setting": scen,
                         **diff_row("MAE(frozen)-MAE(sliding)", fr, sl)})
            rows.append({"model": model, "group": "Drift_size", "setting": scen,
                         **diff_row("MAE(sliding)-MAE(expanding)", sl, ex)})
    naive_err = err_series("X1", "naive_lag_1", "-", "-")
    for scheme in SCHEMES:
        rows.append({"model": "RF", "group": "vs_lag1_naive", "setting": f"E2 {scheme}",
                     **diff_row("MAE(lag_1)-MAE(RF E2)", naive_err, err_series("X1X6", "RF", "E2", scheme))})
    T2 = pd.DataFrame(rows)
    T2.to_csv(RES / "e2_T2_differences.csv", index=False)
    p("\n== T2 differences (positive = second one more accurate); 95% paired block bootstrap, "
      "7-day blocks (ci7) and 1-day blocks (ci1)")
    p(T2.drop(columns="comparison").to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ---------------- T3: ablation
    rows = []
    for model in ("Ridge", "RF"):
        full = err_series("X1X6", model, "E2", "frozen")
        for abl in ABLATIONS:
            if abl == "Full E2":
                continue
            e = err_series("X4", model, abl, "frozen")
            r = diff_row(f"MAE({abl})-MAE(Full E2)", e, full)
            rows.append({"model": model, "variant": abl, "MAE": e.mean(), "full_MAE": full.mean(), **r})
    T3 = pd.DataFrame(rows)
    T3.to_csv(RES / "e2_T3_ablation.csv", index=False)
    p("\n== T3 ablation on E2, frozen, Full-E2 hyperparameters (diff = MAE(variant) - MAE(Full E2))")
    p(T3.drop(columns="comparison").to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ---------------- T4: slices
    tmax = frozen_train(d).temp.max()
    info = te[["timestamp", "Hour", "weekday", "holiday_yes", "rain", "snow", "temp", "month"]].copy()
    info["hour_group"] = np.select([info.Hour <= 5, info.Hour.between(7, 9), info.Hour.between(17, 19)],
                                   ["night 0-5", "morning 7-9", "evening 17-19"], default="other")
    info["day_type"] = np.select([info.holiday_yes == 1, info.weekday < 5], ["holiday", "weekday"], default="weekend")
    info["precip"] = np.where((info.rain > 0) | (info.snow > 0), "precip", "dry")
    info["hot"] = np.where(info.temp > tmax, f"temp > {tmax}", f"temp <= {tmax}")
    info["month"] = info.month.astype(str)

    def slice_table(model, scen, scheme, experiment="X1X6"):
        sub = P[(P.experiment == experiment) & (P.model == model) & (P.scenario == scen) & (P.scheme == scheme)]
        sub = sub.merge(info.drop(columns="month"), on="timestamp")
        out = []
        for dim in ("hour_group", "day_type", "month", "precip", "hot"):
            for lev, g in sub.groupby(dim):
                ss = g.groupby("seed").apply(lambda x: pd.Series({
                    "MAE": mae(x.y_true, x.y_pred), "RMSE": rmse(x.y_true, x.y_pred),
                    "signed": signed(x.y_true, x.y_pred)}), include_groups=False).mean()
                n = len(g) // g.seed.nunique()
                my = g.y_true.mean()
                out.append({"slice": dim, "level": str(lev), "n": n, "mean_y": my, "MAE": ss.MAE,
                            "rel_MAE": ss.MAE / my, "RMSE": ss.RMSE, "signed": ss.signed})
        return pd.DataFrame(out)

    T4 = []
    for label, args in [("RF E2 frozen", ("RF", "E2", "frozen")), ("RF E2 expanding", ("RF", "E2", "expanding")),
                        ("lag_1 naive", ("naive_lag_1", "-", "-", "X1"))]:
        t = slice_table(*args)
        t.insert(0, "model", label)
        T4.append(t)
    T4 = pd.concat(T4, ignore_index=True)
    T4.to_csv(RES / "e2_T4_slices.csv", index=False)
    p(f"\n== T4 slices (high-temperature threshold = training max {tmax})")
    p(T4.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # precipitation slice, E1/E2/E3 for RF
    rows = []
    for scheme in ("frozen", "expanding"):
        for scen in SCENS:
            t = slice_table("RF", scen, scheme)
            t = t[t.slice == "precip"]
            for _, r in t.iterrows():
                rows.append({"scheme": scheme, "scenario": scen, "level": r.level, "n": r.n, "MAE": r.MAE,
                             "signed": r.signed})
    PR = pd.DataFrame(rows)
    PR.to_csv(RES / "e2_precip_E123.csv", index=False)
    p("\n== RF precipitation slice by scenario")
    p(PR.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # hour of day
    rows = []
    for label, args in [("RF E2 frozen", ("X1X6", "RF", "E2", "frozen")),
                        ("RF E2 expanding", ("X1X6", "RF", "E2", "expanding")),
                        ("lag_1 naive", ("X1", "naive_lag_1", "-", "-"))]:
        e = err_series(*args)
        h = pd.DataFrame({"Hour": te.Hour.values, "abs_err": e, "y": te.y.values}).groupby("Hour")
        for hr, g in h:
            rows.append({"model": label, "Hour": hr, "n": len(g), "mean_y": g.y.mean(), "MAE": g.abs_err.mean()})
    HR = pd.DataFrame(rows)
    HR.to_csv(RES / "e2_hourly.csv", index=False)
    p("\n== MAE by hour of day")
    p(HR.pivot(index="Hour", columns="model", values="MAE").to_string(float_format=lambda v: f"{v:.1f}"))

    # ---------------- hypotheses, mechanically checked
    def get(group, model, setting):
        r = T2[(T2.group == group) & (T2.model == model) & (T2.setting == setting)].iloc[0]
        return r
    p("\n== Hypothesis checks (definitions in PREREGISTRATION.md)")
    for model in MODELS:
        g = get("Gain_weather", model, "frozen")
        e1 = T1[(T1.model == model) & (T1.scenario == "E1") & (T1.scheme == "frozen")].MAE.iloc[0]
        p(f"H1 {model:5s}: Gain_weather(frozen) {g['diff']:+.2f} [{g.ci7_lo:+.2f}, {g.ci7_hi:+.2f}], "
          f"{100 * g['diff'] / e1:+.2f}% of E1 MAE -> {'supported' if 0 < g['diff'] < 0.1 * e1 else 'not supported'}")
    rel = {}
    for model in MODELS:
        fr = T1[(T1.model == model) & (T1.scenario == "E2") & (T1.scheme == "frozen")].MAE.iloc[0]
        rel[model] = get("Drift_total", model, "E2")["diff"] / fr
    p(f"H2a relative drift E2: " + ", ".join(f"{m} {100 * v:.1f}%" for m, v in rel.items())
      + f" -> {'supported' if rel['RF'] > rel['Ridge'] else 'not supported'} (RF vs Ridge)")
    for model in MODELS:
        g = get("Drift_total", model, "E2")
        p(f"H2b {model:5s}: Drift_total(E2) {g['diff']:+.2f} [{g.ci7_lo:+.2f}, {g.ci7_hi:+.2f}] -> "
          f"{'supported' if g['diff'] > 0 else 'not supported'}")
    for model in MODELS:
        gf, ge = get("Gain_weather", model, "frozen")["diff"], get("Gain_weather", model, "expanding")["diff"]
        p(f"H3 {model:5s}: Gain_weather frozen {gf:+.2f} vs expanding {ge:+.2f} -> "
          f"{'supported' if gf < ge else 'not supported'}")
    for model in MODELS:
        r, s = get("Drift_recency", model, "E2"), get("Drift_size", model, "E2")
        ok = r["diff"] > 0 and abs(r["diff"]) > abs(s["diff"])
        p(f"H4 {model:5s}: recency {r['diff']:+.2f} [{r.ci7_lo:+.2f}, {r.ci7_hi:+.2f}], "
          f"size {s['diff']:+.2f} [{s.ci7_lo:+.2f}, {s.ci7_hi:+.2f}] -> {'supported' if ok else 'not supported'}")

    p(f"\ntest run finished {datetime.now().isoformat(timespec='seconds')}")
    text = "\n".join(lines)
    (RES / "e2_test.txt").write_text(text, encoding="utf-8")
    sys.stdout.write(text + "\n")

    # ---------------- Figure 5: X6 monthly relative MAE
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    nv = M[M.model == "naive_lag_1"].sort_values("month")
    for ax, model in zip(axes, MODELS):
        for scheme, c in zip(SCHEMES, SERIES):
            s = M[(M.model == model) & (M.scenario == "E2") & (M.scheme == scheme)].sort_values("month")
            ax.plot(s.month, s.rel_MAE, color=c, marker="o", label=scheme)
        ax.plot(nv.month, nv.rel_MAE, color=INK2, lw=1, ls="--", label="lag_1 naive")
        ax.set_xticks(TEST_MONTHS, ["Jul", "Aug", "Sep", "Oct", "Nov"])
        ax.set_title(f"{model}, E2", loc="left")
    axes[0].set_ylabel("MAE / month mean rentals")
    axes[0].set_ylim(bottom=0)
    axes[-1].legend(loc="upper right")
    fig.suptitle("X6: relative test MAE by month, three training schemes", x=0.01, ha="left",
                 color=INK, fontsize=10)
    fig.savefig(FIG / "fig5_x6_monthly.png")
    plt.close(fig)

    # ---------------- Figure 6: first test week
    wk = P[(P.timestamp >= "2018-07-01") & (P.timestamp < "2018-07-08")]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    base = wk[(wk.model == "naive_lag_1")].sort_values("timestamp")
    ax.plot(base.timestamp, base.y_true, color=SERIES[0], label="actual")
    for scheme, c in (("frozen", SERIES[1]), ("expanding", SERIES[2])):
        s = wk[(wk.model == "RF") & (wk.scenario == "E2") & (wk.scheme == scheme) & (wk.seed == 42)]
        ax.plot(s.timestamp, s.y_pred, color=c, lw=1.5, label=f"RF E2 {scheme}")
    ax.set_ylabel("Rentals per hour")
    ax.set_title("2018-07-01 to 07-07: actual vs predicted (week fixed in advance, seed 42)", loc="left")
    ax.legend(loc="upper left", ncol=3)
    fig.savefig(FIG / "fig6_week_july.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

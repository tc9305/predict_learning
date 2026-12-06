"""Presentation figures for the final talk: large type, one message per figure.

Every number is read from results/ (and data/master.csv for the monthly means).
Run from final_project/:  ..\\.venv\\Scripts\\python -m slides.make_figures
Output: slides/figures/*.png
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ROOT, load_master
from src.plotstyle import plt, SERIES, INK, INK2, GRID

RES = ROOT / "results"
OUT = ROOT / "slides" / "figures"
BLUE, ORANGE, AQUA, YELLOW = SERIES
GRAY = "#b4b4b4"
FS = 15

plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS - 1, "ytick.labelsize": FS - 1, "legend.fontsize": FS - 1,
                     "savefig.dpi": 200, "savefig.bbox": None})

T1 = pd.read_csv(RES / "e2_T1_overall.csv")
T2 = pd.read_csv(RES / "e2_T2_differences.csv")
M = pd.read_csv(RES / "e2_monthly.csv")
T4 = pd.read_csv(RES / "e2_T4_slices.csv", dtype={"level": str})
XA = pd.read_csv(RES / "e4_ridge_hour.csv")
XB = pd.read_csv(RES / "e4_naive.csv").set_index("baseline")
XC = pd.read_csv(RES / "e4_weather_single.csv")
XD = pd.read_csv(RES / "e4_temp_bins.csv")


def t1(model, scen="-", scheme="-"):
    return float(T1[(T1.model == model) & (T1.scenario == scen) & (T1.scheme == scheme)].MAE.iloc[0])


def t2(model, group, setting):
    return T2[(T2.model == model) & (T2.group == group) & (T2.setting == setting)].iloc[0]


def fig(w, h):
    f, ax = plt.subplots(figsize=(w, h))
    return f, ax


def top_legend(f, handles, labels, top=0.85, ncol=None):
    f.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, 1.0),
             ncol=ncol or len(labels), frameon=False, handlelength=1.2, columnspacing=1.2)
    f.subplots_adjust(top=top)


def box(c):
    return plt.Rectangle((0, 0), 1, 1, color=c)


def save(f, name):
    f.savefig(OUT / name)
    plt.close(f)


def hbar_labels(ax, bars, vals, fmt="{:.0f}", pad=3):
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + pad, b.get_y() + b.get_height() / 2, fmt.format(v),
                va="center", ha="left", color=INK, fontsize=FS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. monthly mean rentals, coloured by split
    d = load_master()
    d = d[d.eligible | (d.split == "warmup") & (d.Functioning == "Yes")]
    d = d[d.Functioning == "Yes"]
    mm = d.groupby(d.timestamp.dt.to_period("M")).y.mean()
    labels = [p.strftime("%b") for p in mm.index]
    split = ["train"] * 6 + ["val"] + ["test"] * 5
    col = {"train": BLUE, "val": YELLOW, "test": ORANGE}
    f, ax = fig(9.0, 3.4)
    bars = ax.bar(range(12), mm.values, color=[col[s] for s in split], width=0.72)
    for b, v in zip(bars, mm.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:.0f}", ha="center", va="bottom", fontsize=FS - 2, color=INK)
    ax.set_xticks(range(12), labels)
    ax.set_ylabel("Mean rentals per hour")
    ax.set_ylim(0, 1650)
    ax.grid(axis="x", visible=False)
    for name, x in (("Train: winter + spring", 2.5), ("Val", 6), ("Test: summer + autumn", 9)):
        ax.text(x, 1640, name, ha="center", va="top", fontsize=FS, color=INK, fontweight="bold")
    f.subplots_adjust(left=0.11, right=0.99, top=0.97, bottom=0.12)
    save(f, "f1_monthly.png")

    # 2. main result: test MAE, E2, frozen and expanding
    rows = [("lag_1 naive", t1("naive_lag_1"), None),
            ("Seasonal naive", XB.MAE["lag_1 + (lag_24 - lag_25)"], None),
            ("Ridge", t1("Ridge", "E2", "frozen"), t1("Ridge", "E2", "expanding")),
            ("KNN", t1("KNN", "E2", "frozen"), t1("KNN", "E2", "expanding")),
            ("Random forest", t1("RF", "E2", "frozen"), t1("RF", "E2", "expanding"))]
    f, ax = fig(5.9, 3.6)
    y = np.arange(len(rows))[::-1]
    h = 0.36
    for yi, (name, fr, ex) in zip(y, rows):
        if ex is None:
            b = ax.barh(yi, fr, height=0.6, color=GRAY)
            hbar_labels(ax, b, [fr])
        else:
            b1 = ax.barh(yi + h / 2, fr, height=h, color=BLUE)
            b2 = ax.barh(yi - h / 2, ex, height=h, color=ORANGE)
            hbar_labels(ax, b1, [fr])
            hbar_labels(ax, b2, [ex])
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("Test MAE (rentals per hour), lower is better")
    ax.set_xlim(0, 270)
    ax.grid(axis="y", visible=False)
    f.subplots_adjust(left=0.27, right=0.97, bottom=0.16)
    top_legend(f, [box(BLUE), box(ORANGE)], ["Trained once", "Retrained monthly"])
    save(f, "f2_main.png")

    # 3. weather penalty: MAE(E2) - MAE(E1) with 95% intervals, frozen vs expanding
    f, ax = fig(5.9, 3.6)
    models = ["Ridge", "KNN", "RF"]
    x = np.arange(3)
    for i, (sc, c) in enumerate((("frozen", BLUE), ("expanding", ORANGE))):
        r = [t2(m, "Gain_weather", sc) for m in models]
        v = [-q["diff"] for q in r]
        lo = [-q.ci7_hi for q in r]
        hi = [-q.ci7_lo for q in r]
        xx = x + (i - 0.5) * 0.36
        ax.bar(xx, v, width=0.34, color=c)
        ax.errorbar(xx, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt="none", ecolor=INK, capsize=4, lw=1.3)
        for xi, vi, hii in zip(xx, v, hi):
            ax.text(xi, hii + 0.8, f"{vi:+.1f}", ha="center", va="bottom", fontsize=FS - 1, color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, ["Ridge", "KNN", "Random forest"])
    ax.set_ylabel("MAE change from adding\nweather (E2 − E1)")
    ax.set_ylim(-12, 32)
    ax.grid(axis="x", visible=False)
    f.subplots_adjust(left=0.2, right=0.98, bottom=0.1)
    top_legend(f, [box(BLUE), box(ORANGE)], ["Trained once", "Retrained monthly"])
    save(f, "f3_weather.png")

    # 4. which weather column: RF, one column at a time
    names = [("E1 + temp_prev", "Temperature"), ("E1 + humidity_prev", "Humidity"),
             ("E1 + wind_prev", "Wind"), ("E1 + rain_prev", "Rain"), ("E1 + snow_prev", "Snow")]
    f, ax = fig(5.9, 3.6)
    y = np.arange(len(names))[::-1]
    for i, (sc, c) in enumerate((("frozen", BLUE), ("expanding", ORANGE))):
        s = XC[(XC.model == "RF") & (XC.scheme == sc)].set_index("variant")
        v = np.array([s.dMAE_vs_E1[k] for k, _ in names])
        lo = np.array([s.ci7_lo[k] for k, _ in names])
        hi = np.array([s.ci7_hi[k] for k, _ in names])
        yy = y + (0.5 - i) * 0.36
        ax.barh(yy, v, height=0.34, color=c)
        ax.errorbar(v, yy, xerr=[v - lo, hi - v], fmt="none", ecolor=INK, capsize=3, lw=1.2)
        for yi, vi, hii in zip(yy, v, hi):
            ax.text(max(hii, 0) + 0.4, yi, f"{vi:+.1f}", va="center", fontsize=FS - 2, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [n for _, n in names])
    ax.set_xlabel("RF MAE change when this one\nweather column is added to E1")
    ax.set_xlim(-5, 16)
    ax.grid(axis="y", visible=False)
    f.subplots_adjust(left=0.24, right=0.97, bottom=0.24)
    top_legend(f, [box(BLUE), box(ORANGE)], ["Trained once", "Retrained monthly"])
    save(f, "f4_weather_columns.png")

    # 5. seasonal drift: RF E2 monthly MAE by scheme
    f, ax = fig(5.9, 3.6)
    months = [7, 8, 9, 10, 11]
    for sc, c, lab in (("frozen", BLUE, "Trained once"), ("expanding", ORANGE, "Retrained, all past data"),
                       ("sliding", AQUA, "Retrained, latest 4,152 h")):
        s = M[(M.model == "RF") & (M.scenario == "E2") & (M.scheme == sc)].set_index("month").MAE
        ax.plot(months, s[months].values, color=c, marker="o", markersize=8, lw=2.5, label=lab)
    ax.set_xticks(months, ["Jul", "Aug", "Sep", "Oct", "Nov"])
    ax.set_ylabel("RF test MAE (E2)")
    ax.set_ylim(40, 150)
    ax.legend(loc="lower left")
    f.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.1)
    save(f, "f5_drift_monthly.png")

    # 6. drift decomposition, E2: recency vs size (stacked)
    f, ax = fig(5.9, 3.6)
    y = np.arange(3)[::-1]
    for yi, m, lab in zip(y, models, ["Ridge", "KNN", "Random forest"]):
        rec, siz, tot = (t2(m, g, "E2")["diff"] for g in ("Drift_recency", "Drift_size", "Drift_total"))
        fr = t1(m, "E2", "frozen")
        ax.barh(yi, rec, height=0.55, color=AQUA)
        ax.barh(yi, siz, left=rec + 0.4, height=0.55, color=YELLOW)
        ax.text(rec + siz + 1.2, yi, f"{tot:+.1f}  ({100 * tot / fr:.0f}%)", va="center", fontsize=FS, color=INK)
    ax.set_yticks(y, ["Ridge", "KNN", "Random forest"])
    ax.set_xlabel("MAE reduction, frozen → retrained (E2)")
    ax.set_xlim(0, 27)
    ax.grid(axis="y", visible=False)
    f.subplots_adjust(left=0.27, right=0.97, bottom=0.16)
    top_legend(f, [box(AQUA), box(YELLOW)], ["From newer data", "From more data"])
    save(f, "f6_drift_split.png")

    # 7. bias by temperature band
    bands = list(dict.fromkeys(XD.temp_band))
    f, ax = fig(5.9, 3.6)
    x = np.arange(len(bands))
    for i, (sc, c, lab) in enumerate((("frozen", BLUE, "Trained once"), ("expanding", ORANGE, "Retrained monthly"))):
        s = XD[XD.scheme == sc].set_index("temp_band").reindex(bands)
        ax.bar(x + (i - 0.5) * 0.38, s.signed.values, width=0.36, color=c, label=lab)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [b.replace("-29.4", "–29") .replace(">29.4", ">29.4") for b in bands], fontsize=FS - 2)
    ax.set_xlabel("Target-hour temperature (°C)")
    ax.set_ylabel("Mean error (pred − actual)")
    ax.legend(loc="upper left")
    f.subplots_adjust(left=0.16, right=0.98, top=0.97, bottom=0.2)
    save(f, "f7_temp_bias.png")

    # 8. error slices: RF E2 frozen vs expanding
    sl = [("hour_group", "morning 7-9", "Morning peak"), ("hour_group", "evening 17-19", "Evening peak"),
          ("hour_group", "night 0-5", "Night 0–5"), ("precip", "precip", "Rain or snow"),
          ("hot", "temp > 29.4", "Above 29.4 °C")]
    f, ax = fig(5.9, 3.6)
    y = np.arange(len(sl))[::-1]
    for i, (lab, c, txt) in enumerate((("RF E2 frozen", BLUE, "Trained once"),
                                       ("RF E2 expanding", ORANGE, "Retrained monthly"))):
        s = T4[T4.model == lab]
        v = [float(s[(s.slice == a) & (s.level == b)].MAE.iloc[0]) for a, b, _ in sl]
        yy = y + (0.5 - i) * 0.36
        b = ax.barh(yy, v, height=0.34, color=c)
        hbar_labels(ax, b, v)
    ax.set_yticks(y, [t for _, _, t in sl])
    ax.set_xlabel("RF test MAE (E2)")
    ax.set_xlim(0, 260)
    ax.grid(axis="y", visible=False)
    f.subplots_adjust(left=0.27, right=0.97, bottom=0.16)
    top_legend(f, [box(BLUE), box(ORANGE)], ["Trained once", "Retrained monthly"])
    save(f, "f8_slices.png")

    # 9. Ridge hour encoding
    var = [("E2 (sin/cos hour)", "sin/cos hour\n(main spec)"), ("E2 + hour one-hot", "24-hour\none-hot"),
           ("E2 + hour one-hot + hour x weekend", "one-hot +\nhour × weekend")]
    f, ax = fig(5.9, 3.6)
    x = np.arange(3)
    for i, (sc, c, lab) in enumerate((("frozen", BLUE, "Trained once"), ("expanding", ORANGE, "Retrained monthly"))):
        s = XA[XA.scheme == sc].set_index("variant")
        v = [s.MAE[k] for k, _ in var]
        xx = x + (i - 0.5) * 0.36
        ax.bar(xx, v, width=0.34, color=c, label=lab)
        for xi, vi in zip(xx, v):
            ax.text(xi, vi + 3, f"{vi:.0f}", ha="center", va="bottom", fontsize=FS - 1, color=INK)
    seas = XB.MAE["lag_1 + (lag_24 - lag_25)"]
    ax.axhline(seas, color=INK2, lw=1.5, ls="--")
    ax.set_xticks(x, [n for _, n in var], fontsize=FS - 2)
    ax.set_ylabel("Ridge test MAE (E2)")
    ax.set_ylim(0, 225)
    ax.grid(axis="x", visible=False)
    f.subplots_adjust(left=0.15, right=0.98, bottom=0.2)
    top_legend(f, [box(BLUE), box(ORANGE), plt.Line2D([], [], color=INK2, ls="--", lw=1.5)],
               ["Trained once", "Retrained monthly", f"Seasonal naive ({seas:.0f})"], top=0.8, ncol=2)
    save(f, "f9_ridge_hour.png")
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

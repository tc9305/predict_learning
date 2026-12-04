"""Data description (no model, no test errors): Figures 1-2 and the season numbers.

Run from final_project/:  ..\\.venv\\Scripts\\python -m experiments.e0_describe
Output: results/e0_describe.txt, figures/fig1_monthly_mean.png, figures/fig2_temp_vs_rentals.png
"""
import sys

import numpy as np
import pandas as pd

from src.data import ROOT, load_master
from src.plotstyle import plt, SERIES, INK, INK2

OUT = ROOT / "results" / "e0_describe.txt"
SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]


def main():
    df = load_master()
    func = df[df["Functioning"] == "Yes"]
    lines = []
    p = lines.append

    p("== Counts (raw / eligible / train / val / test)")
    p(str({"raw": len(df), "eligible": int(df.eligible.sum()),
           **{s: int((df.eligible & (df.split == s)).sum()) for s in ("train", "val", "test")}}))
    p(f"non-functioning hours: {int((df.Functioning == 'No').sum())}")
    nf = df[df.Functioning == "No"].groupby(df.timestamp.dt.to_period("M")).size()
    p("non-functioning hours by month: " + ", ".join(f"{k}: {v}" for k, v in nf.items()))

    p("\n== Mean rentals per functioning hour, by season")
    p(func.groupby("Seasons")["y"].mean().reindex(SEASON_ORDER).round(1).to_string())

    p("\n== Mean rentals per functioning hour, by month")
    monthly = func.groupby(func.timestamp.dt.to_period("M"))["y"].agg(["mean", "size"])
    p(monthly.round(1).to_string())

    p("\n== Mean rentals at 0-10 C, by season (two boundary conventions)")
    for label, mask in [("0 <= T <= 10", (func.temp >= 0) & (func.temp <= 10)),
                        ("0 <= T < 10", (func.temp >= 0) & (func.temp < 10))]:
        g = func[mask].groupby("Seasons")["y"].agg(["mean", "size"]).reindex(SEASON_ORDER)
        p(f"{label}:\n{g.round(1).to_string()}")

    tr = df[df.eligible & (df.split == "train")]
    te = df[df.eligible & (df.split == "test")]
    tmax = tr.temp.max()
    p(f"\n== Training max temperature (target hour): {tmax}")
    p(f"share of test hours above it: {(te.temp > tmax).mean():.4f} "
      f"({int((te.temp > tmax).sum())} of {len(te)})")
    p(f"training max rentals: {tr.y.max()}; share of test hours above it: "
      f"{(te.y > tr.y.max()).mean():.4f}")

    p("\n== Mean rentals by 2 C temperature bin and season (functioning hours, >= 30 hours per bin)")
    bins = np.arange(-18, 41, 2)
    func = func.assign(tbin=pd.cut(func.temp, bins))
    tab = func.groupby(["Seasons", "tbin"], observed=True)["y"].agg(["mean", "size"])
    tab = tab[tab["size"] >= 30]
    for s in SEASON_ORDER:
        sub = tab.loc[s]
        p(f"{s}: " + "; ".join(f"{iv.left:+.0f}..{iv.right:+.0f}: {m:.0f}"
                               for iv, m in zip(sub.index, sub["mean"])))

    text = "\n".join(lines)
    OUT.write_text(text, encoding="utf-8")
    sys.stdout.write(text + "\n")

    # ---- Figure 1: monthly mean, coloured by the split the month belongs to
    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels = [str(m) for m in monthly.index]
    split_of = {"2017-12": "train", "2018-06": "val"}
    colors, legend_done = [], set()
    for i, lab in enumerate(labels):
        s = split_of.get(lab, "test" if lab >= "2018-07" else "train")
        c = {"train": SERIES[0], "val": SERIES[1], "test": SERIES[2]}[s]
        name = {"train": "Train (Dec-May)", "val": "Validation (Jun)", "test": "Test (Jul-Nov)"}[s]
        ax.bar(i, monthly["mean"].iloc[i], color=c, width=0.8,
               label=None if s in legend_done else name)
        legend_done.add(s)
    ax.set_xticks(range(len(labels)), [l[2:] for l in labels], rotation=0)
    ax.set_ylabel("Mean rentals per hour")
    ax.set_title("Mean hourly rentals by month (functioning hours)", loc="left")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.savefig(ROOT / "figures" / "fig1_monthly_mean.png")
    plt.close(fig)

    # ---- Figure 2: temperature vs rentals, binned means per season (line), raw points in grey
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(func.temp, func.y, s=2, color="#c2c2c2", alpha=0.35, linewidths=0, zorder=1)
    dy = {"Winter": 0, "Spring": -9, "Summer": 0, "Autumn": 9}   # keep end labels apart
    for s, c in zip(SEASON_ORDER, SERIES):
        sub = tab.loc[s]
        x = [iv.mid for iv in sub.index]
        ax.plot(x, sub["mean"], color=c, marker="o", label=s, zorder=3)
        ax.annotate(s, (x[-1], sub["mean"].iloc[-1]), xytext=(5, dy[s]),
                    textcoords="offset points", color=INK, va="center", fontsize=8)
    ax.axvline(tmax, color=INK2, lw=1, ls="--", zorder=2)
    ax.text(tmax + 0.3, ax.get_ylim()[1] * 0.95, f"training max {tmax} °C",
            color=INK2, fontsize=8, va="top")
    ax.set_xlabel("Temperature in the target hour (°C)")
    ax.set_ylabel("Rentals per hour")
    ax.set_title("Temperature vs rentals: mean per 2 °C bin, by season", loc="left")
    ax.legend(loc="upper left")
    fig.savefig(ROOT / "figures" / "fig2_temp_vs_rentals.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

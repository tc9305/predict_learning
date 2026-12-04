"""Independent checks for teammates (does not re-select anything, only re-verifies).

Run from final_project/:  ..\\.venv\\Scripts\\python -m experiments.e9_checks
Output: results/e9_checks.txt
"""
import json
import sys

import numpy as np
import pandas as pd

from src.data import ROOT, CSV, load_master
from src.features import SCENARIOS, W_PREV
from src.models import eligible, fit_predict, frozen_train, test_rows, mae

RES = ROOT / "results"
lines = []


def check(name, ok, detail=""):
    lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def main():
    m = load_master()
    raw = pd.read_csv(CSV, encoding="latin-1")
    raw.columns = ["Date", "y", "Hour", "temp", "humidity", "wind", "vis", "dew", "solar",
                   "rain", "snow", "Seasons", "Holiday", "Functioning"]
    raw["timestamp"] = pd.to_datetime(raw.Date, format="%d/%m/%Y") + pd.to_timedelta(raw.Hour, unit="h")
    by_ts = raw.set_index("timestamp")

    # 1. lags via timestamp lookup (not shift)
    d = eligible(m)
    worst = 0.0
    for k in (1, 24, 168):
        looked_up = by_ts.y.reindex(d.timestamp - pd.Timedelta(hours=k)).values
        worst = max(worst, float(np.max(np.abs(looked_up - d[f"lag_{k}"].values))))
    check("lag_1/24/168 equal y at timestamp - k hours (timestamp join)", worst == 0, f"max diff {worst}")

    # 2. E2 weather = weather of the previous clock hour; E3 = target hour
    prev = by_ts[["temp", "humidity", "wind", "rain", "snow"]].reindex(d.timestamp - pd.Timedelta(hours=1)).values
    check("E2 weather columns equal the previous hour's raw weather",
          np.allclose(prev, d[W_PREV].values))
    check("no E2 weather column equals the target-hour column for all rows",
          not any(np.allclose(d[f"{w}_prev"], d[f"{w}_now"]) for w in ("temp", "humidity", "wind")))

    # 3. what happens if we dropped non-functioning hours BEFORE shifting (the wrong order)
    wrong = raw[raw.Functioning == "Yes"].sort_values("timestamp").reset_index(drop=True)
    wrong["lag_24_wrong_ts"] = wrong.timestamp.shift(24)
    wrong = wrong[wrong.timestamp.isin(d.timestamp)]
    bad = int((wrong.timestamp - wrong.lag_24_wrong_ts != pd.Timedelta(hours=24)).sum())
    lines.append(f"[INFO] drop-then-shift(24) would mis-align {bad} of {len(d)} eligible rows")

    # 4. whitelist: scenario columns never include target or management columns
    forbidden = {"y", "split", "eligible", "Functioning", "timestamp", "Seasons", "Holiday"}
    check("scenario whitelists exclude target and management columns",
          all(not (set(c) & forbidden) for c in SCENARIOS.values()))
    check("E2 contains no target-hour weather", not any(c.endswith("_now") for c in SCENARIOS["E2"]))

    # 5. recompute headline metrics from the saved prediction file
    P = pd.read_csv(RES / "predictions_test.csv.gz", parse_dates=["timestamp"])
    T1 = pd.read_csv(RES / "e2_T1_overall.csv")
    worst = 0.0
    for (exp, model, scen, scheme), g in P.groupby(["experiment", "model", "scenario", "scheme"]):
        mae_seed = g.groupby("seed").apply(lambda x: mae(x.y_true, x.y_pred), include_groups=False).mean()
        row = T1[(T1.experiment == exp) & (T1.model == model) & (T1.scenario == scen) & (T1.scheme == scheme)]
        worst = max(worst, abs(mae_seed - row.MAE.iloc[0]))
    check("T1 MAE recomputed from predictions_test.csv.gz", worst < 1e-9, f"max diff {worst:.2e}")
    check("every model/scheme predicts the same 3,425 timestamps",
          P.groupby(["experiment", "model", "scenario", "scheme", "seed"]).size().eq(3425).all())

    # 6. decomposition identity Drift_total = recency + size
    T2 = pd.read_csv(RES / "e2_T2_differences.csv").set_index(["model", "group", "setting"])["diff"]
    gap = max(abs(T2[(mo, "Drift_total", s)] - T2[(mo, "Drift_recency", s)] - T2[(mo, "Drift_size", s)])
              for mo in ("Ridge", "KNN", "RF") for s in ("E1", "E2", "E3"))
    check("Drift_total = Drift_recency + Drift_size", gap < 1e-9, f"max diff {gap:.2e}")

    # 7. RF refit reproduces the saved predictions (determinism with a fixed seed)
    cfg = json.loads((RES / "frozen_config.json").read_text(encoding="utf-8"))
    pv, *_ = fit_predict("RF", cfg["selected"]["RF/E2"]["params"], SCENARIOS["E2"],
                         frozen_train(d), test_rows(d), seed=42)
    saved = P[(P.experiment == "X1X6") & (P.model == "RF") & (P.scenario == "E2")
              & (P.scheme == "frozen") & (P.seed == 42)].sort_values("timestamp").y_pred.values
    diff = float(np.max(np.abs(pv - saved)))
    check("RF E2 frozen seed 42 refit equals saved predictions", diff < 1e-6, f"max diff {diff:.2e}")

    # 8. no test row in any training window: checked by assertions inside e2_test.run_scheme
    lines.append("[INFO] training-window ordering (train max timestamp < first predicted hour) is asserted "
                 "inside experiments/e2_test.py for every monthly refit")

    text = "\n".join(lines)
    (RES / "e9_checks.txt").write_text(text, encoding="utf-8")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()

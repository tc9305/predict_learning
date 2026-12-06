"""Exploratory: re-select hyperparameters every month (planned as a supplement in the plan, run after
the test results were seen, so it is NOT a preregistered test).

For each test month m (E2 features):
  select : train 2017-12-08 .. end of month m-2, validate on month m-1, pick by MAE (same grids as e1)
  refit  : train 2017-12-08 .. end of month m-1 with the chosen hyperparameters, predict month m
Compared with the preregistered expanding scheme, which keeps the June-selected hyperparameters.
RF selection uses seed 42; the final refit uses seeds 42/43/44 like the main results.

Run from final_project/:  ..\\.venv\\Scripts\\python -m experiments.e5_monthly_reselect
Output: results/e5_monthly_reselect.txt, results/e5_monthly_reselect.csv
"""
import json

import numpy as np
import pandas as pd

from src.data import ROOT, TEST_MONTHS, TRAIN_START, load_master
from src.features import SCENARIOS
from src.models import GRIDS, eligible, fit_predict, mae, month_start, test_rows
from experiments.e2_test import boot_diff, run_scheme, seeds_for

RES = ROOT / "results"
COLS = SCENARIOS["E2"]


def main():
    cfg = json.loads((RES / "frozen_config.json").read_text(encoding="utf-8"))
    d = eligible(load_master())
    te = test_rows(d)
    ts = te.timestamp
    lines, rows, chosen = [], [], []
    p = lines.append
    p("Exploratory: monthly hyperparameter re-selection (E2), run after the test results were seen.")
    for model in ("Ridge", "KNN", "RF"):
        fixed = cfg["selected"][f"{model}/E2"]["params"]
        pred = {s: [] for s in seeds_for(model)}
        for m in TEST_MONTHS:
            val_start = month_start(m - 1)
            sel_tr = d[(d.timestamp >= TRAIN_START) & (d.timestamp < val_start)]
            sel_va = d[(d.timestamp >= val_start) & (d.timestamp < month_start(m))]
            grid = [(g, mae(sel_va.y, fit_predict(model, g, COLS, sel_tr, sel_va, 42)[0])) for g in GRIDS[model]]
            best, best_val = min(grid, key=lambda x: x[1])
            chosen.append({"model": model, "month": m, "params": json.dumps(best), "val_month": m - 1,
                           "val_MAE": best_val, "same_as_june": best == fixed})
            tr = d[(d.timestamp >= TRAIN_START) & (d.timestamp < month_start(m))]
            tgt = te[te.timestamp.dt.month == m]
            assert tr.timestamp.max() < tgt.timestamp.min()
            for s in pred:
                pv, *_ = fit_predict(model, best, COLS, tr, tgt, s)
                pred[s].append(pv)
        re_err = np.mean([np.abs(te.y.values - np.concatenate(v)) for v in pred.values()], axis=0)
        re_mae = float(np.mean([mae(te.y.values, np.concatenate(v)) for v in pred.values()]))
        fx = [run_scheme(d, model, fixed, COLS, "expanding", s, 4152) for s in seeds_for(model)]
        fx_err = np.mean([(r.y_true - r.y_pred).abs().values for r in fx], axis=0)
        lo, hi = boot_diff(fx_err, re_err, ts, 7)
        rows.append({"model": model, "MAE_expanding_fixed": fx_err.mean(), "MAE_expanding_reselect": re_mae,
                     "diff_fixed_minus_reselect": fx_err.mean() - re_mae, "ci7_lo": lo, "ci7_hi": hi})
        print("done", model, flush=True)
    R, C = pd.DataFrame(rows), pd.DataFrame(chosen)
    R.to_csv(RES / "e5_monthly_reselect.csv", index=False)
    C.to_csv(RES / "e5_monthly_params.csv", index=False)
    p("\n== Hyperparameters chosen each month (validated on the previous month)")
    p(C.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    p("\n== Expanding scheme, E2: fixed June hyperparameters vs monthly re-selection "
      "(diff = fixed - reselect, positive = re-selection better; 7-day block bootstrap)")
    p(R.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    text = "\n".join(lines)
    (RES / "e5_monthly_reselect.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

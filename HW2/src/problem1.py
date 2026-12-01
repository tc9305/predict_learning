"""Problem 1 driver: 300 realizations x {pure noise, sine-squared} x {n=30, n=100};
box plots in the style of Cherkassky Figs. 4.10-4.11 (whiskers 5/95%, box 25/75%, line 50%)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .model_selection import run, METHODS, TARGETS

SETTINGS = [(30, 20), (100, 25)]          # (n, max DoF considered)
TITLES = {'pure_noise': 'Pure Gaussian noise, $\\sigma=1$',
          'sine_squared': 'Sine-squared target, $\\sigma=0.2$'}


def _box(ax, data, labels, log=False):
    stats = []
    for d, lab in zip(data, labels):
        q5, q25, q50, q75, q95 = np.percentile(d, [5, 25, 50, 75, 95])
        stats.append({'label': lab, 'whislo': q5, 'q1': q25, 'med': q50, 'q3': q75,
                      'whishi': q95, 'fliers': []})
    ax.bxp(stats, showfliers=False, medianprops={'color': 'C3'})
    if log:
        ax.set_yscale('log')


def summarize(df):
    g = df.groupby(['target', 'n', 'method'])
    out = g.agg(risk_p5=('risk', lambda s: s.quantile(.05)), risk_median=('risk', 'median'),
                risk_p95=('risk', lambda s: s.quantile(.95)), risk_mean=('risk', 'mean'),
                dof_median=('dof', 'median'), dof_mean=('dof', 'mean'),
                dof_p95=('dof', lambda s: s.quantile(.95)))
    true = df.assign(hit=df.dof == df.target.map(lambda t: TARGETS[t]['true_dof']))
    out['pct_true_dof'] = 100 * true.groupby(['target', 'n', 'method']).hit.mean()
    return out.reset_index()


def main(root: Path, reps: int = 300):
    tables, figures = root / 'results' / 'tables', root / 'results' / 'figures'
    tables.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (n, max_dof) in enumerate(SETTINGS):
        for j, target in enumerate(TARGETS):
            rows += run(target, n, max_dof, reps=reps, seed=1000 * i + j)
    df = pd.DataFrame(rows)
    df.to_csv(tables / 'problem1_all_runs.csv', index=False)
    summary = summarize(df)
    summary.to_csv(tables / 'problem1_summary.csv', index=False, float_format='%.5g')

    for n, max_dof in SETTINGS:
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
        for col, target in enumerate(TARGETS):
            sub = df[(df.n == n) & (df.target == target)]
            _box(axes[0, col], [sub[sub.method == m].risk for m in METHODS], METHODS, log=True)
            _box(axes[1, col], [sub[sub.method == m].dof for m in METHODS], METHODS)
            axes[0, col].set_title(TITLES[target])
            axes[1, col].axhline(TARGETS[target]['true_dof'], ls='--', c='gray', lw=1)
            axes[1, col].set_ylim(0, max_dof + 1)
        axes[0, 0].set_ylabel('Risk (MSE)'); axes[1, 0].set_ylabel('Degrees of freedom')
        fig.suptitle(f'Model selection, trigonometric polynomials, n = {n} ({reps} realizations)')
        fig.tight_layout()
        fig.savefig(figures / f'problem1_n{n}.png', dpi=150); plt.close(fig)
    return df, summary


if __name__ == '__main__':
    main(Path(__file__).resolve().parents[1])

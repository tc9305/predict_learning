"""Problem 1: model selection for trigonometric (cosine) polynomial regression.

Follows Cherkassky, Section 4.4 (pp. 142-144):
  repeat many realizations -> each method picks DoF -> record prediction risk.

Model with max cosine index m:  f_m(x) = w0 + sum_{k=1..m} w_k cos(2*pi*k*x),  DoF = m + 1
(same basis as HW1 problem 2.11).

Risk = MSE between the fitted model and the noise-free target on a large independent test
set, which matches the scale of Fig. 4.11 (pure-noise risk ~1e-3, far below sigma^2 = 1).
"""
import numpy as np

TWO_PI = 2 * np.pi


def design(x: np.ndarray, dof: int) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), np.cos(TWO_PI * np.outer(x, np.arange(1, dof)))])


# ---- penalization factors r(p), p = DoF / n  (Section 2.4 eq. 2.11-2.13, Section 4.4 eq. 4.15)
def r_fpe(p, n):
    return (1 + p) / (1 - p)


def r_sc(p, n):
    return 1 + p * np.log(n) / (1 - p)


def r_gcv(p, n):
    return 1 / (1 - p) ** 2


def r_vc(p, n):
    inner = p - p * np.log(p) + np.log(n) / (2 * n)
    return np.inf if inner >= 1 else 1 / (1 - np.sqrt(inner))


ANALYTIC = {'fpe': r_fpe, 'sc': r_sc, 'gcv': r_gcv, 'vc': r_vc}
METHODS = ['fpe', 'sc', 'gcv', 'vc', 'cv']

TARGETS = {
    'pure_noise':   {'f': lambda x: np.zeros_like(x), 'sigma': 1.0, 'true_dof': 1},
    'sine_squared': {'f': lambda x: np.sin(TWO_PI * x) ** 2, 'sigma': 0.2, 'true_dof': 3},
}


def fit_all(x, y, max_dof):
    """OLS for every DoF; returns training MSE and leave-one-out MSE (exact via hat matrix)."""
    emp, loo, coefs = [], [], []
    for dof in range(1, max_dof + 1):
        X = design(x, dof)
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ w
        h = np.einsum('ij,ji->i', X, np.linalg.pinv(X))          # leverages diag(X X^+)
        emp.append(np.mean(resid ** 2))
        loo.append(np.mean((resid / np.clip(1 - h, 1e-12, None)) ** 2))
        coefs.append(w)
    return np.array(emp), np.array(loo), coefs


def select(emp, loo, n):
    dofs = np.arange(1, len(emp) + 1)
    picks = {}
    for name, r in ANALYTIC.items():
        score = np.array([e * r(d / n, n) for e, d in zip(emp, dofs)])
        picks[name] = int(dofs[np.argmin(score)])
    picks['cv'] = int(dofs[np.argmin(loo)])
    return picks


def run(target: str, n: int, max_dof: int, reps: int = 300, n_test: int = 2000, seed: int = 0):
    spec = TARGETS[target]
    rng = np.random.default_rng(seed)
    x_test = rng.uniform(0, 1, n_test)
    f_test = spec['f'](x_test)
    rows = []
    for rep in range(reps):
        x = rng.uniform(0, 1, n)
        y = spec['f'](x) + rng.normal(0, spec['sigma'], n)
        emp, loo, coefs = fit_all(x, y, max_dof)
        for method, dof in select(emp, loo, n).items():
            risk = np.mean((design(x_test, dof) @ coefs[dof - 1] - f_test) ** 2)
            rows.append({'target': target, 'n': n, 'rep': rep, 'method': method,
                         'dof': dof, 'fit_mse': emp[dof - 1], 'risk': risk})
    return rows

"""HW3 Problem 3: repeat Example 6.3 with RBF (a) and MLP (b) networks.

Run from HW3/:  ..\\.venv\\Scripts\\python -m practice.p3_mine

Data (Example 6.1): x ~ U[0, 1], y = sin^2(2 pi x) + N(0, 0.1^2), n = 30.
RBF (Example 6.3 + lecture_set07 p.21-22, lecture_set05 p.28):
  f_m(x) = w_0 + sum_j w_j exp(-(x - v_j)^2 / (2 alpha_j^2))
  centers v_j: batch GLA (k-means) on the x-values
  widths alpha_j = gamma * r_j, r_j = distance to the closest other center, 1 <= gamma <= 3
  gamma: chosen by leave-one-out cross-validation on the training data
  weights w: linear least squares
MLP (Example 6.1 + lecture_set07 p.47-55):
  f(x) = w_0 + sum_j w_j s(v_0j + u v_1j),  s = logistic sigmoid, u = standardized x
  on-line backpropagation with momentum, squared loss, learning rate decreasing 0.05 -> 0.001,
  30000 epochs (thorough minimization of training MSE), small initial weights in [-0.5, 0.5],
  10 random initial weights; keep the run with the lowest training MSE
"""
import os

import numpy as np

N_TRAIN = 30
NOISE_SD = 0.1
DATA_SEED = 0
HIDDEN_UNITS = [2, 5, 10, 15, 20, 25]          # HW3.pdf
GAMMA_GRID = np.linspace(1.0, 3.0, 9)          # lecture_set07 p.22: 1 <= gamma <= 3
DATA_PATH = "data/sine2_train.csv"
X_TEST = np.linspace(0.0, 1.0, 2001)           # dense grid for risk and plots

EPOCHS = 30000                 # passes through the 30 samples
LR_INIT, LR_FINAL = 0.05, 0.001                # lecture_set07 p.53: learning rate schedule (initial, final)
MOMENTUM = 0.9                 # lecture_set07 p.55: momentum term
INIT_RANGE = 0.5               # lecture_set07 p.53: small initial weights
N_RESTARTS = 10                # random initial weights per m


def target(x):
    return np.sin(2 * np.pi * x) ** 2


def make_data(seed=DATA_SEED, n=N_TRAIN):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    return x, target(x) + rng.normal(0.0, NOISE_SD, n)


def load_or_make_data():
    """Same 30 samples for RBF and MLP: saved once to data/sine2_train.csv."""
    if not os.path.exists(DATA_PATH):
        x, y = make_data()
        np.savetxt(DATA_PATH, np.column_stack([x, y]), delimiter=",", header="x,y", comments="")
    xy = np.loadtxt(DATA_PATH, delimiter=",", skiprows=1)
    return xy[:, 0], xy[:, 1]


def risk(predict):
    """Prediction risk: mean squared difference from the noiseless target on X_TEST."""
    return np.mean((predict(X_TEST) - target(X_TEST)) ** 2)


# ---------------------------------------------------------------- RBF network
def gla_centers(x, m, seed=0, max_iter=100):
    """Batch GLA (k-means) in 1-D, started from m distinct training x-values."""
    rng = np.random.default_rng(seed)
    c = np.sort(rng.choice(x, m, replace=False))
    for _ in range(max_iter):
        label = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)          # nearest center
        new = np.array([x[label == j].mean() if np.any(label == j) else c[j] for j in range(m)])
        if np.allclose(new, c):
            break
        c = new
    return np.sort(c)


def rbf_widths(c, gamma):
    """alpha_j = gamma * r_j, r_j = distance from center j to the closest other center."""
    d = np.abs(c[:, None] - c[None, :])
    np.fill_diagonal(d, np.inf)
    return gamma * d.min(axis=1)


def rbf_design(x, c, alpha):
    """Columns: 1, z_1(x), ..., z_m(x) with Gaussian z_j."""
    z = np.exp(-(x[:, None] - c[None, :]) ** 2 / (2 * alpha[None, :] ** 2))
    return np.column_stack([np.ones_like(x), z])


def rbf_weights(x, y, c, alpha):
    return np.linalg.lstsq(rbf_design(x, c, alpha), y, rcond=None)[0]


def loo_error(x, y, c, alpha):
    """Leave-one-out CV: refit the weights without sample i, predict sample i."""
    err = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        w = rbf_weights(x[keep], y[keep], c, alpha)
        err.append((rbf_design(x[i:i + 1], c, alpha) @ w - y[i])[0] ** 2)
    return np.mean(err)


def train_rbf(x, y, m, seed=0):
    """Non-adaptive RBF training (lecture_set07 p.22), width chosen by LOO CV."""
    c = gla_centers(x, m, seed)
    cv = [loo_error(x, y, c, rbf_widths(c, g)) for g in GAMMA_GRID]
    gamma = GAMMA_GRID[int(np.argmin(cv))]
    alpha = rbf_widths(c, gamma)
    w = rbf_weights(x, y, c, alpha)
    model = {"centers": c, "alpha": alpha, "w": w, "gamma": gamma, "cv": min(cv)}
    model["predict"] = lambda t: rbf_design(t, c, alpha) @ w
    return model


# ---------------------------------------------------------------- MLP network
def sigmoid(t):
    return 1.0 / (1.0 + np.exp(-t))


def train_mlp(x, y, m, seed=0, restarts=N_RESTARTS, epochs=EPOCHS):
    """On-line backprop (lecture_set07 p.51) with momentum (p.55).

    All restarts are trained side by side: every weight array has a leading axis of length `restarts`.
    """
    rng = np.random.default_rng(seed)
    mu, sd = x.mean(), x.std()
    u = (x - mu) / sd                                          # p.53: pre-scale input to mean 0, variance 1
    R, n = restarts, len(x)
    v0 = rng.uniform(-INIT_RANGE, INIT_RANGE, (R, m))          # hidden biases v_0j
    v1 = rng.uniform(-INIT_RANGE, INIT_RANGE, (R, m))          # hidden weights v_1j
    w = rng.uniform(-INIT_RANGE, INIT_RANGE, (R, m + 1))       # output weights, w[:, 0] = w_0
    dv0, dv1, dw = np.zeros_like(v0), np.zeros_like(v1), np.zeros_like(w)
    k, k_max = 0, epochs * n
    for _ in range(epochs):
        for i in rng.permutation(n):                           # present the samples in random order
            lr = LR_INIT * (LR_FINAL / LR_INIT) ** (k / k_max)
            k += 1
            z = sigmoid(v0 + u[i] * v1)                        # forward pass: z_j
            y_hat = w[:, 0] + (z * w[:, 1:]).sum(axis=1)
            d0 = y_hat - y[i]                                  # delta_0 = y_hat - y
            d1 = d0[:, None] * z * (1 - z) * w[:, 1:]          # delta_1j = delta_0 g'(a_j) w_j(k)
            new_w = w - lr * d0[:, None] * np.column_stack([np.ones(R), z]) + MOMENTUM * dw
            new_v0 = v0 - lr * d1 + MOMENTUM * dv0
            new_v1 = v1 - lr * d1 * u[i] + MOMENTUM * dv1
            dw, dv0, dv1 = new_w - w, new_v0 - v0, new_v1 - v1  # Delta w(k) = w(k) - w(k-1)
            w, v0, v1 = new_w, new_v0, new_v1

    def predict_run(t, r):
        z = sigmoid(v0[r] + ((t - mu) / sd)[:, None] * v1[r])
        return w[r, 0] + z @ w[r, 1:]

    train_mse = np.array([np.mean((predict_run(x, r) - y) ** 2) for r in range(R)])
    run_risk = np.array([risk(lambda t, r=r: predict_run(t, r)) for r in range(R)])
    best = int(np.argmin(train_mse))                           # thorough minimization: lowest training MSE
    return {"train_mse_runs": train_mse, "risk_runs": run_risk, "best": best,
            "predict": lambda t: predict_run(t, best)}


# ---------------------------------------------------------------- plotting
def plot_fits(x, y, models, title, path, show_centers=False):
    """2 x 3 panels like textbook Fig. 6.11: true function (solid), estimate (dashed), data (circles)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    for ax, (m, model) in zip(axes.ravel(), models.items()):
        ax.plot(X_TEST, target(X_TEST), color="#555555", linewidth=2, label="true function")
        ax.plot(X_TEST, model["predict"](X_TEST), color="#257de0", linewidth=2, linestyle="--",
                label="estimate")
        ax.scatter(x, y, s=22, facecolors="none", edgecolors="#1a1a1a", linewidths=1, label="training data")
        if show_centers:
            ax.scatter(model["centers"], np.full(m, -0.52), marker="^", s=30, color="#f47230",
                       label="RBF centers")
        ax.set_title(f"m = {m}   risk = {risk(model['predict']):.4f}", fontsize=10)
        ax.set_ylim(-0.6, 1.4)
        ax.grid(color="#e6e6e6", linewidth=0.6)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    x, y = load_or_make_data()
    print(f"training data: n = {len(x)}, x in [{x.min():.3f}, {x.max():.3f}], saved in {DATA_PATH}")

    # ---------- (a) RBF network ----------
    rbf = {m: train_rbf(x, y, m) for m in HIDDEN_UNITS}
    print("\n(a) RBF network")
    print(f"{'m':>3s} {'gamma':>6s} {'min alpha':>10s} {'LOO MSE':>10s} {'train MSE':>10s} {'risk':>8s}")
    for m, model in rbf.items():
        train_mse = np.mean((model["predict"](x) - y) ** 2)
        print(f"{m:3d} {model['gamma']:6.2f} {model['alpha'].min():10.4f} {model['cv']:10.4f} "
              f"{train_mse:10.4f} {risk(model['predict']):8.4f}")
    plot_fits(x, y, rbf, "RBF network, 30 training samples", "practice/p3_rbf_fits.png", show_centers=True)
    print("saved practice/p3_rbf_fits.png")

    # ---------- (b) MLP network ----------
    mlp = {m: train_mlp(x, y, m) for m in HIDDEN_UNITS}
    print(f"\n(b) MLP network ({N_RESTARTS} random initial weights, {EPOCHS} epochs)")
    print(f"{'m':>3s} {'train MSE':>10s} {'risk':>8s}   {'risk over the runs: min / median / max':s}")
    for m, model in mlp.items():
        b, rr = model["best"], model["risk_runs"]
        print(f"{m:3d} {model['train_mse_runs'][b]:10.4f} {rr[b]:8.4f}   "
              f"{rr.min():.4f} / {np.median(rr):.4f} / {rr.max():.4f}")
    plot_fits(x, y, mlp, "MLP network, 30 training samples", "practice/p3_mlp_fits.png")
    print("saved practice/p3_mlp_fits.png")

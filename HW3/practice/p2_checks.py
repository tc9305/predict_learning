"""HW3 Problem 2 checks: numerical verification of the backpropagation rules.

Run from HW3/:  ..\\.venv\\Scripts\\python -m practice.p2_checks

Notation follows lecture_set07 p.47 (MLP) and lecture_set08 p.22 (cross-entropy):
  a_j = sum_i x_i v_ij,  z_j = s(a_j),  z_0 = 1
  b   = sum_j w_j z_j,   y_hat = s(b)            (sigmoid output = estimate of P(y=1|x))
  L   = -[ y ln y_hat + (1 - y) ln(1 - y_hat) ]   (one sample)
Claims:
  P2-L4: dL/db = y_hat - y
  P2-L5: dL/dw_j  = delta_0 z_j,          delta_0  = y_hat - y
         dL/dv_ij = delta_1j x_i,         delta_1j = delta_0 g'(a_j) w_j
         J classes (softmax output, L = -sum_q y_q ln y_hat_q):
         delta_0q = y_hat_q - y_q,  delta_1j = g'(a_j) sum_q delta_0q w_jq
"""
import numpy as np


def s(t):
    return 1.0 / (1.0 + np.exp(-t))


def cross_entropy(y_hat, y):
    return -(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))


def numeric_dL_db(b, y, h=1e-6):
    """Central finite difference of L with respect to the output activation b."""
    return (cross_entropy(s(b + h), y) - cross_entropy(s(b - h), y)) / (2 * h)


if __name__ == "__main__":
    print("Check 1: dL/db = y_hat - y   (cross-entropy loss, sigmoid output)")
    print(f"{'b':>6s} {'y':>3s} {'y_hat':>8s} {'numeric':>10s} {'y_hat-y':>10s} {'abs diff':>10s}")
    worst = 0.0
    for b in [-4.0, -1.0, 0.0, 0.5, 3.0]:
        for y in [0, 1]:
            y_hat = s(b)
            num = numeric_dL_db(b, y)
            formula = y_hat - y
            worst = max(worst, abs(num - formula))
            print(f"{b:6.1f} {y:3d} {y_hat:8.4f} {num:10.6f} {formula:10.6f} {abs(num - formula):10.2e}")
    print(f"largest abs difference: {worst:.2e}")

    print("\nCheck 2: error signal when the network is confidently wrong (y = 1)")
    print(f"{'y_hat':>7s} {'cross-entropy: y_hat-y':>24s} {'squared loss: (y_hat-y)y_hat(1-y_hat)':>40s}")
    for y_hat in [0.5, 0.1, 0.01, 0.001]:
        ce = y_hat - 1
        sq = (y_hat - 1) * y_hat * (1 - y_hat)
        print(f"{y_hat:7.3f} {ce:24.4f} {sq:40.6f}")

    # ---------- Check 3: full backprop for a binary MLP classifier ----------
    rng = np.random.default_rng(0)
    d, m = 3, 4                                   # inputs, hidden units
    V = rng.normal(size=(d + 1, m))               # V[i, j] = v_ij, row 0 = bias v_0j
    w = rng.normal(size=m + 1)                    # w[0] = bias w_0
    x = np.concatenate([[1.0], rng.normal(size=d)])   # x_0 = 1

    def loss_binary(V, w, x, y):
        z = np.concatenate([[1.0], s(x @ V)])     # z_0 = 1, z_j = s(a_j)
        return cross_entropy(s(z @ w), y)

    def backprop_binary(V, w, x, y):
        a = x @ V
        z = np.concatenate([[1.0], s(a)])
        y_hat = s(z @ w)
        delta0 = y_hat - y                        # output error signal
        g_prime = s(a) * (1 - s(a))               # g'(a_j) for sigmoid hidden units
        delta1 = delta0 * g_prime * w[1:]         # hidden error signals (j = 1..m)
        return np.outer(x, delta1), delta0 * z    # dL/dv_ij = delta_1j x_i, dL/dw_j = delta_0 z_j

    def numeric_grad(f, P, h=1e-6):
        G = np.zeros_like(P)
        for idx in np.ndindex(P.shape):
            Pp, Pm = P.copy(), P.copy()
            Pp[idx] += h
            Pm[idx] -= h
            G[idx] = (f(Pp) - f(Pm)) / (2 * h)
        return G

    print("\nCheck 3: binary MLP (d = 3 inputs, m = 4 hidden units), backprop vs finite differences")
    for y in [0, 1]:
        gV, gw = backprop_binary(V, w, x, y)
        nV = numeric_grad(lambda P: loss_binary(P, w, x, y), V)
        nw = numeric_grad(lambda P: loss_binary(V, P, x, y), w)
        print(f"  y = {y}: max |diff| for w = {np.abs(gw - nw).max():.2e}, for V = {np.abs(gV - nV).max():.2e}")

    # ---------- Check 4: J-class MLP with softmax output ----------
    J = 3
    W = rng.normal(size=(m + 1, J))               # W[j, q] = w_jq
    Y = np.eye(J)[1]                              # 1-of-J target: class 2

    def softmax(t):
        e = np.exp(t - t.max())
        return e / e.sum()

    def loss_multi(V, W, x, Y):
        z = np.concatenate([[1.0], s(x @ V)])
        return -(Y * np.log(softmax(z @ W))).sum()

    def backprop_multi(V, W, x, Y):
        a = x @ V
        z = np.concatenate([[1.0], s(a)])
        delta0 = softmax(z @ W) - Y               # delta_0q = y_hat_q - y_q
        delta1 = s(a) * (1 - s(a)) * (W[1:] @ delta0)   # g'(a_j) sum_q delta_0q w_jq
        return np.outer(x, delta1), np.outer(z, delta0)

    gV, gW = backprop_multi(V, W, x, Y)
    nV = numeric_grad(lambda P: loss_multi(P, W, x, Y), V)
    nW = numeric_grad(lambda P: loss_multi(V, P, x, Y), W)
    print(f"\nCheck 4: {J}-class MLP with softmax output, backprop vs finite differences")
    print(f"  max |diff| for W = {np.abs(gW - nW).max():.2e}, for V = {np.abs(gV - nV).max():.2e}")

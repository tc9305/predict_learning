"""HW3 Problem 1: batch SOM clustering of 17 European languages.

Run from HW3/:  ..\\.venv\\Scripts\\python practice\\p1_mine.py
"""
import numpy as np
import pandas as pd

# ---------- settings (HW3.pdf: 4 x 4 SOM; textbook Section 6.7: 1 -> 0.15, 70 iterations) ----------
KNOTS = 4
ALPHA_INIT, ALPHA_FINAL = 1.0, 0.15
K_MAX = 70
SEED = 0

# language groups used to discuss the map (textbook: Slavic, Germanic, Romance; Finnish-Estonian)
GROUPS = {
    "Slavic": ["Polish", "Czech", "Slovakian", "Croatian"],
    "Romance": ["Portuguese", "French", "Spanish", "Italian"],
    "Germanic": ["Norwegian", "Swedish", "Danish", "Dutch", "German", "English"],
    "Finnic": ["Finnish", "Estonian"],
    "Hungarian": ["Hungarian"],
}
# 5 hues from the dataviz palette, checked all-pairs: CVD dE >= 8.3, normal-vision dE >= 17.2
GROUP_COLORS = {
    "Slavic": "#008a17",     # green
    "Romance": "#257de0",    # blue
    "Germanic": "#ec4647",   # red
    "Finnic": "#f2a600",     # yellow
    "Hungarian": "#00b894",  # aqua
}


def load_data(path="data/euro_lang.csv"):
    """Return language names and the 17 x 270 binary feature matrix."""
    df = pd.read_csv(path)                      # 270 rows x 17 columns
    return list(df.columns), df.values.T.astype(float)


def map_coordinates(knots=KNOTS):
    """z = (j - 1) / knots in each direction (lecture_set06 p.33). Unit u: row u // knots, column u % knots."""
    g = np.arange(knots) / knots
    return np.array([(z1, z2) for z2 in g for z1 in g])


def nearest_unit(X, C):
    """Projection step: index of the closest center for every sample."""
    d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def train_som(X, seed=SEED, knots=KNOTS, k_max=K_MAX, a_init=ALPHA_INIT, a_final=ALPHA_FINAL):
    """Batch SOM (lecture_set06 p.29, p.32). Returns final centers and winning unit of each sample."""
    Z = map_coordinates(knots)
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), knots * knots, replace=False)].copy()   # initial centers: random samples
    for k in range(1, k_max + 1):
        alpha = a_init * (a_final / a_init) ** (k / k_max)               # exponential decrease
        win = nearest_unit(X, C)                                         # step 1: projection
        zdist2 = ((Z[:, None, :] - Z[win][None, :, :]) ** 2).sum(axis=2) # distance in map space
        K = np.exp(-zdist2 / (2 * alpha ** 2))                           # Gaussian neighborhood
        C = (K @ X) / K.sum(axis=1, keepdims=True)                       # step 2: kernel smoothing
    return C, nearest_unit(X, C)


def map_cells(langs, win, knots=KNOTS):
    """List of members for each of the knots*knots units."""
    return [[langs[i] for i in range(len(langs)) if win[i] == u] for u in range(knots * knots)]


def print_map(langs, win, knots=KNOTS):
    cells = map_cells(langs, win, knots)
    print(f"empty units = {sum(1 for c in cells if not c)}")
    for row in range(knots - 1, -1, -1):                 # top row = largest z2
        print(" | ".join(f"{', '.join(cells[row * knots + col]) or '-':34s}" for col in range(knots)))


def group_of(lang):
    return next(g for g, members in GROUPS.items() if lang in members)


def plot_map(langs, win, path, knots=KNOTS):
    """4 x 4 grid, each unit filled with a tint of its language group color."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch, Rectangle

    cells = map_cells(langs, win, knots)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for u, members in enumerate(cells):
        row, col = u // knots, u % knots
        if members:
            color = GROUP_COLORS[group_of(members[0])]
            tint = tuple(0.30 * c + 0.70 for c in to_rgb(color))   # 30% color on white keeps text readable
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor=tint, edgecolor="white", linewidth=4))
            ax.add_patch(Rectangle((col + 0.06, row + 0.06), 0.88, 0.88, fill=False,
                                   edgecolor=color, linewidth=2))
            ax.text(col + 0.5, row + 0.5, "\n".join(members), ha="center", va="center",
                    fontsize=9, color="#1a1a1a")
        else:
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor="#f3f3f3", edgecolor="white", linewidth=4))
    ax.set_xlim(0, knots)
    ax.set_ylim(0, knots)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(knots) + 0.5, [f"{z:.2f}" for z in np.arange(knots) / knots])
    ax.set_yticks(np.arange(knots) + 0.5, [f"{z:.2f}" for z in np.arange(knots) / knots])
    ax.set_xlabel("map coordinate $z_1$")
    ax.set_ylabel("map coordinate $z_2$")
    ax.tick_params(length=0, colors="#555555")
    for side in ax.spines.values():
        side.set_visible(False)
    handles = [Patch(facecolor=tuple(0.30 * c + 0.70 for c in to_rgb(col)), edgecolor=col, linewidth=2, label=g)
               for g, col in GROUP_COLORS.items()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, title="Language group")
    ax.set_title("4 x 4 batch SOM of 17 languages (body-part words)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    langs, X = load_data()
    print("data shape:", X.shape)

    # ---------- L1: Euclidean distance between every pair of languages ----------
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)   # squared distance = number of differing letters
    np.fill_diagonal(D2, np.inf)
    print(f"\n{'language':11s} {'nearest':11s} d2   {'2nd':11s} d2   mean d2")
    for i, name in enumerate(langs):
        j1, j2 = np.argsort(D2[i])[:2]
        mean_d2 = D2[i][np.isfinite(D2[i])].mean()
        print(f"{name:11s} {langs[j1]:11s} {D2[i, j1]:3.0f}  "
              f"{langs[j2]:11s} {D2[i, j2]:3.0f}  {mean_d2:6.1f}")

    # ---------- L2: batch SOM with seed 0 ----------
    C, win = train_som(X, seed=SEED)
    final_alpha = ALPHA_INIT * (ALPHA_FINAL / ALPHA_INIT)
    print(f"\nfinal alpha = {final_alpha:.3f}, seed = {SEED}")
    print_map(langs, win)

    # ---------- L3: figure for the report ----------
    plot_map(langs, win, "practice/p1_som_map.png")
    print("\nsaved practice/p1_som_map.png")

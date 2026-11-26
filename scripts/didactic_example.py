"""Running example of the paper: four versions of a photograph compared on two dimensions.

The example introduces the concepts with numbers that can be checked by hand; it is not
data. Exposure and saturation are ideal-point dimensions with triangular membership
mu_f(i) = max(0, 1 - |x_f(i) - m_f| / L), and the precisifications are the weights
w on exposure and 1 - w on saturation, uniform on [0, 1] (the simplex for F = 2). The
model part uses illustrative strengths and parameters, stated below.

Usage
-----
    python scripts/didactic_example.py

Prints the memberships, the vagueness index of every pair (with and without tolerance),
the tie probabilities of the tie stage for eta in {-1, 0, 1} and the direction
probabilities for two judges; writes results/didactic_example.png.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import config as C  # noqa: E402

ITEMS = {"A": (50, 52), "B": (62, 44), "C": (72, 60), "D": (70, 62)}   # (exposure, saturation)
IDEAL = (50, 60)
HALF_WIDTH = 40
EPSILON = 0.05
THETA = {"A": 1.0, "B": -1.5, "C": 0.6, "D": 0.6}                     # illustrative strengths
NU0, GAMMA = 0.5, 1.0
BETAS = (0.5, 3.0)


def membership(x, m):
    return max(0.0, 1 - abs(x - m) / HALF_WIDTH)


def shares(d1, d2, eps):
    """P+, P-, P0 for d(w) = w d1 + (1 - w) d2 with w uniform on [0, 1] (closed form)."""
    def frac_above(c):            # share of w in [0, 1] with d(w) > c
        if np.isclose(d1, d2):
            return float(d2 > c)
        w0 = (c - d2) / (d1 - d2)
        return float(np.clip(1 - w0, 0, 1)) if d1 > d2 else float(np.clip(w0, 0, 1))
    def frac_below(c):            # share with d(w) < c
        if np.isclose(d1, d2):
            return float(d2 < c)
        w0 = (c - d2) / (d1 - d2)
        return float(np.clip(w0, 0, 1)) if d1 > d2 else float(np.clip(1 - w0, 0, 1))
    pp, pm = frac_above(eps), frac_below(-eps)
    return pp, pm, 1 - pp - pm


def p_tie(nu, d):
    return nu / (nu + GAMMA * np.exp(d / 2) + np.exp(-d / 2))


def main():
    mu = {k: tuple(membership(x, m) for x, m in zip(v, IDEAL)) for k, v in ITEMS.items()}
    print("memberships (exposure, saturation):", {k: tuple(round(u, 2) for u in v) for k, v in mu.items()})
    rows = {}
    for a, b in itertools.combinations(ITEMS, 2):
        d1, d2 = mu[a][0] - mu[b][0], mu[a][1] - mu[b][1]
        out = []
        for eps in (0.0, EPSILON):
            pp, pm, p0 = shares(d1, d2, eps)
            out.append((pp, pm, p0, 2 * min(pp, pm)))
        rows[a + b] = out[1][3]
        print(f"{a}{b}: diffs ({d1:+.2f}, {d2:+.2f})  eps=0: v={out[0][3]:.3f}   "
              f"eps={EPSILON}: P+={out[1][0]:.3f} P-={out[1][1]:.3f} P0={out[1][2]:.3f} v={out[1][3]:.3f}")
    for eta in (-1.0, 0.0, 1.0):
        print(f"eta={eta:+.0f}: P(tie) " + "  ".join(
            f"{p}={p_tie(NU0 * np.exp(eta * rows[p]), THETA[p[0]] - THETA[p[1]]):.3f}"
            for p in ("AB", "AC", "BC", "CD")))
    for beta in BETAS:
        print(f"beta={beta}: P(i > j | no tie) " + "  ".join(
            f"{p}={1 / (1 + np.exp(-(np.log(GAMMA) + beta * (THETA[p[0]] - THETA[p[1]])))):.3f}" for p in ("AB", "AC")))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    col = {"A": "#1f77b4", "B": "#7f7f7f", "C": "#d62728", "D": "#2ca02c"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.linspace(0, 100, 401)
    for f, title in enumerate(["Exposure (ideal point 50)", "Saturation (ideal point 60)"]):
        ax[f].plot(x, np.maximum(0, 1 - np.abs(x - IDEAL[f]) / HALF_WIDTH), color="black", lw=1.5)
        for k, v in ITEMS.items():
            ax[f].plot(v[f], mu[k][f], "o", color=col[k], ms=8)
            ax[f].annotate(f"{k}: {mu[k][f]:.2f}", (v[f], mu[k][f]), textcoords="offset points",
                           xytext=(8, 4 if k == "D" else -14), color=col[k])
        ax[f].set_title(title)
        ax[f].set_xlabel("measured attribute $x_f(i)$")
        ax[f].set_ylabel("membership $\\mu_f(i)$")
        ax[f].set_ylim(-0.05, 1.12)
    w = np.linspace(0, 1, 201)
    ax[2].axhspan(-EPSILON, EPSILON, color="#dddddd", label="$|d| \\leq \\varepsilon$")
    for p, c in [("AB", "#1f77b4"), ("AC", "#d62728"), ("BC", "#9467bd"), ("CD", "#2ca02c")]:
        d1, d2 = mu[p[0]][0] - mu[p[1]][0], mu[p[0]][1] - mu[p[1]][1]
        ax[2].plot(w, w * d1 + (1 - w) * d2, lw=2, color=c, label=f"{p[0]} vs {p[1]}")
    ax[2].axhline(0, color="black", lw=0.8)
    ax[2].set_xlabel("weight on exposure $w$")
    ax[2].set_ylabel("advantage $d_{ij}(w)$")
    ax[2].set_title("Verdict of each precisification")
    ax[2].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    out = C.RESULTS_DIR / "didactic_example.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=150)
    print("figure:", out)


if __name__ == "__main__":
    main()

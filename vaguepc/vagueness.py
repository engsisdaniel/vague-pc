"""Pairwise vagueness index.

Let mu_f(i) in [0, 1] be the membership of item i in dimension f. A precisification is
a weight vector w in the admissible set W (here, by default, the simplex), and the
weighted advantage of i over j is

    d_ij(w) = sum_f w_f (mu_f(i) - mu_f(j)).

With tolerance eps >= 0, the fractions of W in which i wins, j wins, or the items are
indistinguishable are P+_ij, P-_ij and P0_ij = 1 - P+_ij - P-_ij, and the index is

    v_ij = 2 min(P+_ij, P-_ij).

A pair is vague only when admissible precisifications disagree on the direction of
the preference by more than the tolerance; dominated pairs (P-_ij = 0 or P+_ij = 0)
and equivalent pairs (P0_ij = 1) get v_ij = 0. With eps = 0, v_ij = 1 - |2 R(i,j) - 1|,
where R(i,j) is the pairwise winning index of SMAA (Lahdelma and Salminen, 2001).

Construction for REPID: every dimension is of ideal-point type; the ideal point of a
dimension in a scene is the median over the five expert renderings, and the
suitability a_f(i) is minus the distance to it. Membership is a strictly increasing
transform of suitability, so by Proposition 1 of the paper the set of vague pairs
(with eps = 0 and W the simplex) does not depend on the choice of transform.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config as C


def suitability(items: pd.DataFrame, dimensions: dict = C.DIMENSIONS) -> np.ndarray:
    """Suitability a_f(i) = -(distance of item i to the scene's ideal point), (n_items, F)."""
    a = np.zeros((len(items), len(dimensions)))
    expert = items["version"].isin(C.EXPERT_VERSIONS)
    for k, columns in enumerate(dimensions.values()):
        dist2 = np.zeros(len(items))
        for col in columns:
            ideal = items[expert].groupby("scene")[col].median()          # m_f(b)
            dist2 += (items[col].values - items["scene"].map(ideal).values) ** 2
        a[:, k] = -np.sqrt(dist2)
    return a


def membership(a: np.ndarray, kind: str = C.MEMBERSHIP) -> np.ndarray:
    """Membership mu_f(i) = h_f(a_f(i)) with h_f strictly increasing.

    ranks     empirical distribution function of a_f over all items (main choice);
    linear    min-max rescaling of a_f;
    gaussian  exp(-dist^2 / (2 sigma^2)), dist = -a_f, sigma = median positive distance.
    """
    mu = np.zeros_like(a)
    for k in range(a.shape[1]):
        x = a[:, k]
        if kind == "ranks":
            mu[:, k] = rankdata(x, method="average") / len(x)
        elif kind == "linear":
            mu[:, k] = (x - x.min()) / (x.max() - x.min())
        elif kind == "gaussian":
            dist = -x
            sigma = np.median(dist[dist > 0])
            mu[:, k] = np.exp(-dist ** 2 / (2 * sigma ** 2))
        else:
            raise ValueError(kind)
    return mu


def sample_weights(n_dims: int, weight_set: str = C.WEIGHT_SET, n: int = C.N_WEIGHTS,
                   seed: int = C.SEED, bounds: tuple = C.BOUNDED_WEIGHTS) -> np.ndarray:
    """n precisifications drawn uniformly from W, shape (n, n_dims).

    simplex  uniform on the simplex (Dirichlet with unit parameters);
    bounded  uniform on the simplex restricted to bounds[0] <= w_f <= bounds[1] (rejection).
    """
    rng = np.random.default_rng(seed)
    if weight_set == "simplex":
        return rng.dirichlet(np.ones(n_dims), size=n)
    if weight_set == "bounded":
        lo, hi = bounds
        accepted, total = [], 0
        while total < n:
            w = rng.dirichlet(np.ones(n_dims), size=n)
            w = w[((w >= lo) & (w <= hi)).all(1)]
            accepted.append(w)
            total += len(w)
        return np.concatenate(accepted)[:n]
    raise ValueError(weight_set)


def vagueness_index(mu: np.ndarray, pairs: np.ndarray, weights: np.ndarray,
                    eps: float = C.EPSILON, block: int = 400) -> pd.DataFrame:
    """P+, P-, P0, v and the dominated/equivalent flags for each (left, right) pair."""
    left, right = pairs[:, 0], pairs[:, 1]
    diff = mu[left] - mu[right]
    n = len(pairs)
    p_plus, p_minus = np.empty(n), np.empty(n)
    wt = weights.T
    for s in range(0, n, block):
        d = diff[s:s + block] @ wt                    # d_ij(w) for every precisification
        p_plus[s:s + block] = (d > eps).mean(1)
        p_minus[s:s + block] = (d < -eps).mean(1)
    p_zero = 1.0 - p_plus - p_minus
    equivalent = p_zero >= 1.0 - 1e-12
    dominated = ((p_minus == 0) | (p_plus == 0)) & ~equivalent
    return pd.DataFrame({"left": left, "right": right, "p_plus": p_plus, "p_minus": p_minus,
                         "p_zero": p_zero, "v": 2.0 * np.minimum(p_plus, p_minus),
                         "dominated": dominated, "equivalent": equivalent})


def compute(dataset: dict, dimensions: dict = C.DIMENSIONS, kind: str = C.MEMBERSHIP,
            weight_set: str = C.WEIGHT_SET, eps: float = C.EPSILON, n_weights: int = C.N_WEIGHTS,
            drop: str | None = None) -> pd.DataFrame:
    """Index for every observed pair of a dataset built by data.build.

    drop: optional name of a dimension to leave out (sensitivity analysis).
    """
    dims = {k: v for k, v in dimensions.items() if k != drop}
    a = suitability(dataset["items"], dims)
    mu = membership(a, kind)
    w = sample_weights(a.shape[1], weight_set, n_weights)
    return vagueness_index(mu, dataset["pairs"], w, eps)


def attach(dataset: dict, table: pd.DataFrame, transform: str = "identity") -> dict:
    """Copy v (optionally transformed), p0 and the dominated flag of each pair to each vote.

    transform: "identity" (main link, log nu linear in v) or "sqrt" (alternative link,
    log nu linear in sqrt(v)), used in the sensitivity analysis.
    """
    out = dict(dataset)
    v = table["v"].values
    if transform == "sqrt":
        v = np.sqrt(v)
    elif transform != "identity":
        raise ValueError(transform)
    out["v"] = v[dataset["pair_of_vote"]]
    out["dom"] = table["dominated"].values[dataset["pair_of_vote"]].astype(float)
    out["p0"] = table["p_zero"].values[dataset["pair_of_vote"]].astype(float)
    return out

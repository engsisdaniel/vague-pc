"""Competitors for RQ2 (Glickman's strength-dependent ties and Rao–Kupper's threshold).

Checks that the probabilities sum to one and that each competitor recovers its own
parameters from data simulated under it.
Run with ``python -m pytest tests`` or ``python tests/test_competitors.py``.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import model as M  # noqa: E402


def _design(seed, n_scenes=150, n_items=6, votes=60_000):
    rng = np.random.default_rng(seed)
    n = n_scenes * n_items
    group = np.arange(n) // n_items
    theta = rng.normal(0, 1.2, n)
    theta -= (np.bincount(group, theta) / n_items)[group]
    scene = rng.integers(0, n_scenes, votes)
    a, b = rng.integers(0, n_items, votes), rng.integers(1, n_items, votes)
    left = scene * n_items + a
    right = scene * n_items + (a + b) % n_items
    D = {"left": left, "right": right, "y": np.zeros(votes, dtype=np.int8),
         "judge": rng.integers(0, 500, votes), "v": rng.uniform(0, 1, votes),
         "dom": np.zeros(votes), "p0": np.zeros(votes), "n_items": n, "n_judges": 500,
         "item_group": group, "log_gamma": 0.0}
    return rng, theta, D


def _simulate(spec, globals_, seed):
    rng, theta, D = _design(seed)
    m = M.Model(spec, D)
    par = np.concatenate([theta, [globals_[k] for k in m.names]])
    p = m.marginal_probs(par)
    assert np.allclose(p.sum(axis=1), 1.0), "probabilities do not sum to one"
    u = rng.uniform(size=len(p))[:, None]
    D["y"] = (u > np.cumsum(p, axis=1)).sum(axis=1).astype(np.int8)
    return D, theta


def _check(spec, truth, tol, seed):
    D, theta = _simulate(spec, truth, seed)
    f = M.fit(spec, D)
    est = f.globals()
    for k, v in truth.items():
        assert abs(est[k] - v) < tol[k], f"{spec.name}: {k} = {est[k]:.3f}, true {v}"
    r = np.corrcoef(f.theta(), theta)[0, 1]
    assert r > 0.95, f"{spec.name}: correlation of strengths {r:.3f}"
    return est, r


CASES = [
    (M.GLICKMAN_V, {"log_nu0": np.log(0.4), "eta": 1.0, "tie_level": 0.6},
     {"log_nu0": 0.15, "eta": 0.2, "tie_level": 0.15}),
    (M.RAO_KUPPER_V, {"log_margin": np.log(0.3), "eta": 1.0},
     {"log_margin": 0.15, "eta": 0.2}),
]


def test_competitors():
    for k, (spec, truth, tol) in enumerate(CASES):
        _check(spec, truth, tol, seed=10 + k)


if __name__ == "__main__":
    for k, (spec, truth, tol) in enumerate(CASES):
        est, r = _check(spec, truth, tol, seed=10 + k)
        print(f"{spec.name:14s} " + ", ".join(f"{n} = {est[n]:.3f} (true {truth[n]:.3f})" for n in truth)
              + f", corr(theta) = {r:.3f}")
    print("all competitor checks passed")

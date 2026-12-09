"""Check analytic gradients against central finite differences for every model variant.

Run with ``python -m pytest tests`` or ``python tests/test_gradients.py``. The quadrature
centres are held fixed during the check, as they are within an optimisation round.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import model as M  # noqa: E402


def _toy_data(seed=1, n_items=12, n_judges=15, n_votes=600, estimate_gamma=False):
    rng = np.random.default_rng(seed)
    left = rng.integers(0, n_items, n_votes)
    right = (left + rng.integers(1, n_items, n_votes)) % n_items
    return {"left": left, "right": right, "y": rng.integers(0, 3, n_votes).astype(np.int8),
            "judge": rng.integers(0, n_judges, n_votes), "v": rng.uniform(0, 1, n_votes),
            "dom": (rng.uniform(size=n_votes) < 0.3).astype(float),
            "p0": rng.uniform(0, 0.3, n_votes), "n_items": n_items,
            "n_judges": n_judges, "log_gamma": None if estimate_gamma else 0.05}


SPECS = [
    M.DAVIDSON_BEAVER, M.RESTRICTED, M.PROPOSED, M.PENUMBRAL, M.EQUIVALENCE, M.MIXTURE,
    M.RESTRICTED.replace(name="restricted_gamma", estimate_gamma=True),
    M.MIXTURE.replace(name="mixture_no_tau", tau=False),
    M.PROPOSED.replace(name="proposed_multiplicative", form="multiplicative"),
    M.MIXTURE.replace(name="mixture_multiplicative", form="multiplicative"),
    *M.COMPETITORS[1:],
    M.GLICKMAN_V.replace(name="glickman_v_tau_g", tau=True, strength_degree=2),
    M.RAO_KUPPER_V.replace(name="rao_kupper_v_gamma", estimate_gamma=True),
    M.RAO_KUPPER_V.replace(name="rao_kupper_v_level_g", tie_level=True, strength_degree=2),
]


def _check(spec, tol=1e-5):
    D = _toy_data(estimate_gamma=spec.estimate_gamma)
    m = M.Model(spec, D)
    rng = np.random.default_rng(2)
    m.centre, m.scale = rng.normal(0, 0.3, m.J), rng.uniform(0.5, 1.2, m.J)
    par = rng.normal(0, 0.4, m.n + len(m.names))
    _, g = m.objective(par)
    h = 1e-6
    num = np.empty_like(par)
    for k in range(len(par)):
        e = np.zeros_like(par)
        e[k] = h
        num[k] = (m.objective(par + e)[0] - m.objective(par - e)[0]) / (2 * h)
    err = np.max(np.abs(num - g) / np.maximum(1.0, np.abs(num)))
    assert err < tol, f"{spec.name}: max relative gradient error {err:.2e}"
    return err


def test_gradients():
    for spec in SPECS:
        _check(spec)


if __name__ == "__main__":
    for spec in SPECS:
        print(f"{spec.name:20s} max relative error = {_check(spec):.2e}")
    print("all gradient checks passed")

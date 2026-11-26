"""Checks of the two model forms that the gradient test does not cover.

1. With beta_r = 1 (no sharpness) the sequential and multiplicative forms give the same
   probabilities: both are then Davidson–Beaver with tie propensity nu_ij.
2. The per-judge score and curvature with respect to u = log(beta), used to place the
   quadrature nodes, agree with finite differences of the per-judge log-likelihood at
   fixed beta, for both forms.
3. In the sequential form the tie probability does not depend on beta.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import model as M  # noqa: E402
from test_gradients import _toy_data  # noqa: E402


def _par(m, seed=5):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.6, m.n + len(m.names))


def test_forms_agree_without_sharpness():
    D = _toy_data()
    for base in (M.DAVIDSON_BEAVER, M.PROPOSED.replace(tau=False)):
        ms = M.Model(base, D)
        mm = M.Model(base.replace(form="multiplicative"), D)
        par = _par(ms)
        theta, g = ms.split(par)
        idx = np.arange(len(D["y"]))
        ps = np.column_stack(ms._terms(theta, g, idx, 1.0, "probs"))
        pm = np.column_stack(mm._terms(theta, g, idx, 1.0, "probs"))
        assert np.max(np.abs(ps - pm)) < 1e-12, base.name
    return float(np.max(np.abs(ps - pm)))


def _judge_ell(m, theta, g, beta):
    idx = np.arange(len(m.D["y"]))
    b = np.full(len(idx), beta) if np.ndim(beta) == 0 else beta[m.D["judge"]]
    return np.bincount(m.D["judge"], m._terms(theta, g, idx, b, "ell"), m.J)


def test_curvature_in_u():
    D = _toy_data()
    worst = 0.0
    for spec in (M.PROPOSED, M.PROPOSED.replace(form="multiplicative")):
        m = M.Model(spec, D)
        theta, g = m.split(_par(m))
        u = np.random.default_rng(7).normal(0, 0.5, m.J)
        S, H = m._score_curvature_u(theta, g, u)
        h = 1e-4
        f0 = _judge_ell(m, theta, g, np.exp(u))
        fp = _judge_ell(m, theta, g, np.exp(u + h))
        fm = _judge_ell(m, theta, g, np.exp(u - h))
        S_num, H_num = (fp - fm) / (2 * h), (fp - 2 * f0 + fm) / h ** 2
        err = max(np.max(np.abs(S - S_num) / np.maximum(1, np.abs(S_num))),
                  np.max(np.abs(H - H_num) / np.maximum(1, np.abs(H_num))))
        assert err < 1e-4, f"{spec.form}: curvature error {err:.2e}"
        worst = max(worst, err)
    return worst


def test_tie_free_of_beta():
    D = _toy_data()
    m = M.Model(M.PROPOSED, D)
    theta, g = m.split(_par(m))
    idx = np.arange(len(D["y"]))
    t1 = m._terms(theta, g, idx, 0.2, "probs")[2]
    t2 = m._terms(theta, g, idx, 7.0, "probs")[2]
    assert np.max(np.abs(t1 - t2)) < 1e-14
    return float(np.max(np.abs(t1 - t2)))


if __name__ == "__main__":
    print(f"forms agree with beta = 1: max difference {test_forms_agree_without_sharpness():.1e}")
    print(f"score and curvature in u: max relative error {test_curvature_in_u():.1e}")
    print(f"sequential tie probability free of beta: max difference {test_tie_free_of_beta():.1e}")
    print("all form checks passed")

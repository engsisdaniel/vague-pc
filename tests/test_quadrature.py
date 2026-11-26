"""Check the adaptive Gauss–Hermite marginal likelihood against brute-force integration.

For each judge, the integral over u = log(beta) ~ N(0, tau^2) is also computed on a fine
grid (Riemann sum on [-8 tau, 8 tau] with 4001 points). Accuracy decreases as tau grows,
so large tau is checked with more nodes; the analysis reports the same comparison for
every fitted model (model.quadrature_check).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import model as M, simulation as S  # noqa: E402


CASES = [(0.2, 11, 2e-4), (0.8, 11, 2e-4), (2.0, 21, 1e-2)]   # (tau, nodes, tolerance)


def _check(tau=0.8, n_nodes=11, tol=2e-4):
    D, _ = S.simulate(S.Design(n_scenes=8, n_judges=40, votes_per_pair=10, tau=tau), np.random.default_rng(3))
    m = M.Model(M.RESTRICTED, D, n_nodes=n_nodes)
    rng = np.random.default_rng(4)
    par = np.concatenate([rng.normal(0, 1, m.n), [np.log(0.2), 0.8, np.log(tau)]])
    m.update_centres(par)
    approx, _ = m.judge_loglik(par)
    theta, g = m.split(par)
    grid = np.linspace(-8 * tau, 8 * tau, 4001)
    exact = np.zeros(m.J)
    for r in range(m.J):
        idx = np.where(D["judge"] == r)[0]
        ll = np.array([m._terms(theta, g, idx, np.exp(u), "ell").sum() for u in grid])
        logp = ll - 0.5 * (grid / tau) ** 2 - np.log(tau * np.sqrt(2 * np.pi))
        exact[r] = logsumexp(logp) + np.log(grid[1] - grid[0])
    err = np.max(np.abs(approx - exact))
    assert err < tol, f"max quadrature error {err:.2e}"
    return err


def test_quadrature():
    for case in CASES:
        _check(*case)


if __name__ == "__main__":
    for tau, nodes, tol in CASES:
        print(f"tau = {tau}, {nodes} nodes: max abs error of judge log-likelihood = {_check(tau, nodes, tol):.2e}")
    print("quadrature check passed")

"""Checks of the public interface on a small simulated dataset.

Run with ``python tests/test_api.py`` or ``pytest``.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vaguepc import VaguePC, vagueness_index  # noqa: E402
from vaguepc.simulation import Design, simulate  # noqa: E402


def _data(seed=1):
    rng = np.random.default_rng(seed)
    D, _ = simulate(Design(n_scenes=20, n_items=6, n_judges=60, votes_per_pair=15,
                           eta=1.0, tau=0.3, corr_v=0.0), rng)
    labels = np.array([f"item{i}" for i in range(D["n_items"])])
    groups = {labels[i]: i // 6 for i in range(D["n_items"])}
    outcome = np.array(["left", "right", "tie"])[D["y"]]
    return labels[D["left"]], labels[D["right"]], outcome, D["v"], D["judge"], groups


def test_vagueness_index():
    idx = vagueness_index([[0.9, 0.2], [0.4, 0.8], [0.9, 0.9]], [(0, 1), (2, 0)], epsilon=0.0)
    assert idx.loc[0, "v"] > 0.5                       # conflict between dimensions: vague
    assert idx.loc[1, "v"] == 0 and idx.loc[1, "dominated"]   # item 2 at least as good everywhere


def test_fit_test_predict():
    left, right, outcome, v, judge, groups = _data()
    m = VaguePC(order_effect=1.0).fit(left, right, outcome, vagueness=v, judge=judge, groups=groups)
    assert abs(m.params_["eta"] - 1.0) < 0.5            # true eta = 1
    t = m.test_vagueness()
    assert t["p_value"] < 0.01 and t["ci"][0] < m.params_["eta"] < t["ci"][1]
    p = m.predict_proba(left[:10], right[:10], v[:10])
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(m.strengths_.groupby(lambda s: groups[s]).sum(), 0.0, atol=1e-8)


def test_without_vagueness_term():
    left, right, outcome, v, judge, groups = _data()
    full = VaguePC(order_effect=1.0).fit(left, right, outcome, vagueness=v, judge=judge, groups=groups)
    m = VaguePC(vagueness_term=False, order_effect=1.0).fit(left, right, outcome, judge=judge,
                                                              groups=groups)
    assert "eta" not in m.params_ and m.loglik_ <= full.loglik_ + 1e-6   # nested in the full model
    p = m.predict_proba(left[:10], right[:10])
    assert np.allclose(p.sum(axis=1), 1.0)
    try:
        m.test_vagueness()
    except RuntimeError:
        pass
    else:
        raise AssertionError("test_vagueness should fail without the vagueness term")


if __name__ == "__main__":
    test_vagueness_index()
    test_fit_test_predict()
    test_without_vagueness_term()
    print("all api checks passed")

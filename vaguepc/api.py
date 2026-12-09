"""Public, domain-agnostic interface of vaguepc.

Two entry points, independent of the REPID analysis in ``data`` and ``config``:

``vagueness_index``
    Pairwise vagueness index from suitability scores of the items on F dimensions.
``VaguePC``
    The paired comparison model with ties of the paper: tie propensity that depends on
    the vagueness index (optional) and on the strength difference, and judge-level sharpness that
    acts only on the direction of the answer. Fit, test the effect of vagueness and
    predict answers of new judges.

Example
-------
>>> import numpy as np
>>> from vaguepc import vagueness_index, VaguePC
>>> scores = np.array([[0.9, 0.2], [0.4, 0.8], [0.5, 0.5]])   # 3 items, 2 dimensions
>>> index = vagueness_index(scores, pairs=[(0, 1), (0, 2), (1, 2)])
>>> model = VaguePC().fit(left, right, outcome, judge=judge, vagueness=v)   # doctest: +SKIP
>>> model.params_                                                         # doctest: +SKIP
>>> model.test_vagueness()                                                # doctest: +SKIP
>>> model.predict_proba(left_new, right_new, v_new)                       # doctest: +SKIP
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import config as C, model as M, vagueness as V

__all__ = ["vagueness_index", "VaguePC"]

_OUTCOME = {"left": 0, "right": 1, "tie": 2, "l": 0, "r": 1, "t": 2,
            "LEFT": 0, "RIGHT": 1, "TIE": 2, "BOTH": 2, 0: 0, 1: 1, 2: 2}


def vagueness_index(scores, pairs, *, membership: str = "ranks", weight_set: str = "simplex",
                    epsilon: float = 0.02, n_weights: int = 20000, seed: int = 0,
                    bounds: tuple = (0.10, 0.50)) -> pd.DataFrame:
    """Vagueness index of each pair of items.

    Parameters
    ----------
    scores : array (n_items, F)
        Suitability of each item on each dimension of the comparative predicate; higher
        means the item satisfies the dimension better. The scores must come from a
        source independent of the paired judgments to be analysed.
    pairs : array (n_pairs, 2) of item positions (rows of ``scores``).
    membership : "ranks" (empirical distribution function of each column), "linear"
        (min-max rescaling) or "gaussian"; any strictly increasing transform gives the
        same set of vague pairs with epsilon = 0.
    weight_set : "simplex" (all weightings admissible) or "bounded" (each weight between
        ``bounds[0]`` and ``bounds[1]``).
    epsilon : tolerance below which a weighted advantage does not decide the pair.
    n_weights : number of Monte Carlo weight vectors (precisifications).
    seed : seed of the weight sample.

    Returns
    -------
    DataFrame with one row per pair: left, right, p_plus, p_minus, p_zero, v,
    dominated, equivalent.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2:
        raise ValueError("scores must be a 2-D array (n_items, n_dimensions)")
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    mu = V.membership(scores, membership)
    w = V.sample_weights(scores.shape[1], weight_set, n_weights, seed=seed, bounds=bounds)
    return V.vagueness_index(mu, pairs, w, eps=epsilon)


class VaguePC:
    """Paired comparison model with ties explained by vagueness (sequential form).

    The judge first decides whether to tie, with probability
    nu_ij / (nu_ij + gamma e^{d/2} + e^{-d/2}), where d = theta_i - theta_j and
    log nu_ij = log nu_0 + eta v_ij + g(d); if not, the judge picks i with probability
    1 / (1 + e^{-(log gamma + beta_r d)}), with log beta_r ~ N(0, tau^2).

    Parameters
    ----------
    vagueness_term : include eta v_ij in the tie propensity. With False the model has no
        vagueness index (log nu_ij = log nu_0 + g(d)): ties still depend on the strength
        difference and the direction on the judge sharpness, but the model no longer
        separates vagueness from the other causes of ties; ``vagueness`` is then not
        needed and ``test_vagueness`` is unavailable.
    strength_term : include g(d), the dependence of ties on the strength difference.
    judge_sharpness : include the judge-level sharpness beta_r (needs judge ids).
    order_effect : "estimate" to estimate gamma, or a fixed positive value of gamma
        (1.0 means no order effect). Estimate it only when items appear on both sides.
    n_nodes : Gauss–Hermite nodes per judge in the marginal likelihood.
    """

    def __init__(self, vagueness_term: bool = True, strength_term: bool = True,
                 judge_sharpness: bool = True, order_effect="estimate", n_nodes: int = 15):
        self.vagueness_term = vagueness_term
        self.strength_term = strength_term
        self.judge_sharpness = judge_sharpness
        self.order_effect = order_effect
        self.n_nodes = n_nodes

    # ------------------------------------------------------------------ helpers
    def _spec(self, **fixed) -> M.Spec:
        return M.Spec("vaguepc", eta=self.vagueness_term, tau=self.judge_sharpness,
                      strength_degree=C.STRENGTH_DEGREE if self.strength_term else 0,
                      estimate_gamma=(self.order_effect == "estimate"), fixed=dict(fixed))

    def _item_index(self, labels) -> np.ndarray:
        idx = pd.Index(self.items_).get_indexer(pd.Index(labels))
        if (idx < 0).any():
            missing = pd.Index(labels)[idx < 0].unique()[:5].tolist()
            raise ValueError(f"items not seen in fit: {missing}")
        return idx

    def _data(self, left, right, y, judge, v) -> dict:
        log_gamma = None if self.order_effect == "estimate" else float(np.log(self.order_effect))
        n_judges = int(judge.max()) + 1 if len(judge) else 1
        return {"left": left, "right": right, "y": y, "judge": judge, "v": v,
                "dom": np.zeros(len(y)), "p0": np.zeros(len(y)),
                "n_items": len(self.items_), "n_judges": n_judges,
                "item_group": self.groups_, "log_gamma": log_gamma}

    def _vagueness(self, vagueness, n: int) -> np.ndarray:
        if not self.vagueness_term:
            return np.zeros(n)
        if vagueness is None:
            raise ValueError("vagueness is required when vagueness_term=True")
        return np.asarray(vagueness, dtype=float)

    # ---------------------------------------------------------------------- fit
    def fit(self, left, right, outcome, *, vagueness=None, judge=None, groups=None,
            verbose: bool = False) -> "VaguePC":
        """Fit the model by penalised maximum marginal likelihood.

        Parameters
        ----------
        left, right : item labels of each judgment; ``left`` is the item shown first.
        outcome : "left", "right" or "tie" (or 0, 1, 2) for each judgment.
        vagueness : vagueness index of the pair of each judgment (see ``vagueness_index``);
            required when ``vagueness_term`` is True, ignored otherwise.
        judge : judge label of each judgment; required when ``judge_sharpness`` is True.
        groups : optional mapping {item label: group}, for items compared only within
            groups (strengths are centred within each group); one group by default.
        """
        left, right = pd.Index(left), pd.Index(right)
        vagueness = self._vagueness(vagueness, len(left))
        if not (len(left) == len(right) == len(outcome) == len(vagueness)):
            raise ValueError("left, right, outcome and vagueness must have the same length")
        self.items_ = pd.Index(pd.unique(np.concatenate([left.to_numpy(object), right.to_numpy(object)])))
        if groups is None:
            self.groups_ = np.zeros(len(self.items_), dtype=np.int64)
        else:
            g = pd.Series(groups).reindex(self.items_)
            if g.isna().any():
                raise ValueError("groups must give a group for every item")
            self.groups_ = pd.factorize(g.to_numpy())[0].astype(np.int64)
        y = np.array([_OUTCOME[o] for o in outcome], dtype=np.int8)
        if self.judge_sharpness:
            if judge is None:
                raise ValueError("judge is required when judge_sharpness=True")
            jcodes, self.judges_ = pd.factorize(pd.Index(judge), sort=True)
        else:
            jcodes, self.judges_ = np.zeros(len(y), dtype=np.int64), pd.Index(["all"])
        v = np.asarray(vagueness, dtype=float)
        if np.any((v < 0) | (v > 1)) or np.any(~np.isfinite(v)):
            raise ValueError("vagueness must lie in [0, 1]")
        self._D = self._data(self._item_index(left), self._item_index(right), y,
                             jcodes.astype(np.int64), v)
        start = M.fit(M.Spec("start", eta=False, tau=False,
                             estimate_gamma=(self.order_effect == "estimate")), self._D)
        self._fit = M.fit(self._spec(), self._D, base=start, n_nodes=self.n_nodes, verbose=verbose)
        self._null = None
        return self

    # --------------------------------------------------------------- results
    @property
    def loglik_(self) -> float:
        return float(self._fit.loglik)

    @property
    def strengths_(self) -> pd.Series:
        """Estimated strengths theta_i, centred within each group."""
        return pd.Series(self._fit.theta(), index=self.items_, name="strength")

    @property
    def params_(self) -> dict:
        """Global parameters on their natural scale."""
        g = self._fit.globals()
        out = {"eta": float(g["eta"])} if "eta" in g else {}
        out["nu0"] = float(np.exp(g["log_nu0"]))
        out["gamma"] = float(np.exp(g["log_gamma"])) if "log_gamma" in g else float(
            np.exp(self._D["log_gamma"]))
        for k in range(1, C.STRENGTH_DEGREE + 1):
            if f"c{k}" in g:
                out[f"c{k}"] = float(g[f"c{k}"])
        if "log_tau" in g:
            out["tau"] = float(np.exp(g["log_tau"]))
        return out

    def test_vagueness(self, level: float = 0.95, interval: bool = True) -> dict:
        """Two-sided likelihood-ratio test of eta = 0 and Wald interval for eta.

        The interval uses the standard error from the curvature of the profile
        log-likelihood at eta +/- 0.05 (two extra fits); set ``interval=False`` to skip it.
        """
        if not self.vagueness_term:
            raise RuntimeError("the model was fitted with vagueness_term=False")
        if self._null is None:
            self._null = M.fit(self._spec(eta=0.0), self._D, base=self._fit, n_nodes=self.n_nodes)
        lr = max(2.0 * (self._fit.loglik - self._null.loglik), 0.0)
        out = {"eta": self.params_["eta"], "LR": float(lr), "p_value": float(chi2.sf(lr, 1))}
        if interval:
            se = M.profile_se(self._fit, self._D, "eta", level=level)
            out.update({"se": se["se"], "ci": se["ci"], "level": level,
                        "at_optimum": se["at_optimum"]})
        return out

    def predict_proba(self, left, right, vagueness=None) -> pd.DataFrame:
        """Probabilities of left, right and tie for a new judge (sharpness integrated
        over its estimated distribution), for pairs of items seen in the fit."""
        li, ri = self._item_index(left), self._item_index(right)
        n = len(li)
        D = self._data(li, ri, np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.int64),
                       self._vagueness(vagueness, n))
        m = M.Model(self._fit.spec, D, n_nodes=self.n_nodes)
        p = m.marginal_probs(self._fit.par)
        return pd.DataFrame(p, columns=["p_left", "p_right", "p_tie"])

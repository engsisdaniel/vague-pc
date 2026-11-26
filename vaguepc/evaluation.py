"""Out-of-sample evaluation by judge.

Folds are groups of judges (never of votes), so that the habits of a judge cannot leak
from the training to the test fold, and the evaluation answers whether the model
generalises to judges who were not seen. Judges are stratified by activity (number of
votes) because activity is highly concentrated.

Metrics
-------
* Log score: for each test judge, the marginal log-likelihood of all of the judge's
  votes, integrating the unknown sharpness over its fitted distribution; the mean log
  score is the sum over judges divided by the number of votes. The difference between
  two models, Delta, has a standard error computed across judges (ratio estimator).
* Tie score: Brier and logarithmic scores of the binary event "the vote is a tie",
  using the per-vote predictive tie probability for a new judge.
* Calibration: observed tie rate against mean predicted tie probability by bins.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import config as C
from . import model as M


def judge_folds(D: dict, k: int = C.N_FOLDS, seed: int = C.SEED) -> np.ndarray:
    """Fold of each judge, stratified by number of votes."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(D["judge"], minlength=D["n_judges"])
    order = np.lexsort((rng.uniform(size=D["n_judges"]), counts))
    fold = np.empty(D["n_judges"], dtype=np.int64)
    fold[order] = np.arange(D["n_judges"]) % k
    return fold


def _test_judge_loglik(fit_: M.Fit, D_test: dict) -> np.ndarray:
    """Marginal log-likelihood of each test judge under a fitted model."""
    m = M.Model(fit_.spec, D_test, n_nodes=len(fit_.model.x))
    m.update_centres(fit_.par)
    return m.judge_loglik(fit_.par)[0]


def _ratio_se(a: np.ndarray, n: np.ndarray) -> float:
    """Standard error of sum(a)/sum(n) across judges (ratio estimator)."""
    r = a.sum() / n.sum()
    J = len(a)
    return float(np.sqrt(J / (J - 1) * np.sum((a - r * n) ** 2)) / n.sum())


def _fold_task(args):
    """Fit one model on the training judges of a fold and score the test judges."""
    spec, D_tr, D_te, base, n_nodes = args
    fit_ = M.fit(spec, D_tr, base=base, n_nodes=n_nodes)
    ll = _test_judge_loglik(fit_, D_te)
    p_tie = M.Model(spec, D_te).marginal_probs(fit_.par)[:, 2]
    return spec.name, ll, p_tie, fit_.loglik, fit_.seconds


def cross_validate(D: dict, specs: list, start: dict | None = None, k: int = C.N_FOLDS,
                   n_nodes: int = C.N_NODES, jobs: int = 1, verbose: bool = False) -> dict:
    """K-fold cross-validation by judge.

    specs : list of Spec; the first is the reference (Davidson–Beaver).
    start : optional {spec name: Fit on all data} used as warm starts.
    Returns per-judge log scores, per-vote predictive tie probabilities and a summary.
    """
    fold = judge_folds(D, k)
    vote_fold = fold[D["judge"]]
    n_votes = np.bincount(D["judge"], minlength=D["n_judges"]).astype(float)
    ll = {s.name: np.zeros(D["n_judges"]) for s in specs}
    p_tie = {s.name: np.zeros(len(D["y"])) for s in specs}
    seconds = {s.name: 0.0 for s in specs}
    bases = {s.name: (None if not start or s.name not in start else _strip_centres(start[s.name]))
             for s in specs}

    def tasks():
        for f in range(k):
            train, test = vote_fold != f, vote_fold == f
            D_tr, D_te = M.subset(D, train), M.subset(D, test)
            for s in specs:
                yield f, test, D_te, (s, D_tr, D_te, bases[s.name], n_nodes)

    def store(f, test, D_te, result):
        name, l, p, train_ll, sec = result
        ll[name][D_te["original_judge"]] = l
        p_tie[name][test] = p
        seconds[name] += sec
        if verbose:
            print(f"  fold {f + 1}/{k} {name}: train loglik = {train_ll:.1f} ({sec:.0f} s)", flush=True)

    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            pending = [(f, test, D_te, pool.submit(_fold_task, args)) for f, test, D_te, args in tasks()]
            for f, test, D_te, fut in pending:
                store(f, test, D_te, fut.result())
    else:
        for f, test, D_te, args in tasks():
            store(f, test, D_te, _fold_task(args))
    ref = specs[0].name
    is_tie = (D["y"] == 2).astype(float)
    summary = {"n_folds": k, "n_votes": int(n_votes.sum()), "n_judges": int(D["n_judges"]),
               "fit_seconds_total": seconds, "models": {}}
    for s in specs:
        a = ll[s.name]
        entry = {"log_score": float(a.sum() / n_votes.sum()),
                 "tie_brier": float(np.mean((p_tie[s.name] - is_tie) ** 2)),
                 "tie_log_score": float(np.mean(np.log(np.where(is_tie == 1, p_tie[s.name], 1 - p_tie[s.name]))))}
        if s.name != ref:
            diff = a - ll[ref]
            entry["delta_log_score"] = float(diff.sum() / n_votes.sum())
            entry["delta_log_score_se"] = _ratio_se(diff, n_votes)
            judge_brier = lambda p: np.bincount(D["judge"], (p - is_tie) ** 2, D["n_judges"])
            db = judge_brier(p_tie[ref]) - judge_brier(p_tie[s.name])   # positive = better
            entry["delta_tie_brier"] = float(db.sum() / n_votes.sum())
            entry["delta_tie_brier_se"] = _ratio_se(db, n_votes)
        summary["models"][s.name] = entry
    return {"summary": summary, "judge_loglik": ll, "p_tie": p_tie}


def _strip_centres(fit_: M.Fit) -> M.Fit:
    """Warm start with parameters only (judges differ between folds)."""
    return M.Fit(fit_.spec, fit_.par, fit_.loglik, fit_.success, fit_.iterations, _ParametersOnly(fit_.model))


class _ParametersOnly:
    """Stand-in for a Model that exposes the parameter layout but no quadrature centres."""

    def __init__(self, model):
        self.n, self.names, self.J = model.n, model.names, -1
        self.centre_items = model.centre_items


def calibration(p_tie: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Observed tie rate against mean predicted tie probability, by quantile bins."""
    is_tie = (y == 2).astype(float)
    edges = np.unique(np.quantile(p_tie, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.searchsorted(edges, p_tie, side="right") - 1, 0, len(edges) - 2)
    df = pd.DataFrame({"bin": b, "predicted": p_tie, "observed": is_tie})
    out = df.groupby("bin").agg(predicted=("predicted", "mean"), observed=("observed", "mean"),
                                n=("observed", "size")).reset_index()
    out["observed_se"] = np.sqrt(out["observed"] * (1 - out["observed"]) / out["n"])
    return out

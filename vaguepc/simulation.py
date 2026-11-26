"""Simulation study: data generator and per-replication metrics.

Design (one cell of the factorial)
----------------------------------
n_scenes scenes with n_items items each; all pairs within a scene are compared, each
in a single random orientation, by votes_per_pair distinct judges drawn from n_judges.
Strengths theta ~ N(0, 1). Sharpness log beta_r ~ N(0, tau^2).

Vagueness index: a latent score per pair combines closeness of strengths,
-|theta_i - theta_j| (standardised), with independent noise, with weight
``corr_v`` on closeness. A fraction ``p_zero`` of pairs (lowest latent scores) gets
v = 0, mimicking dominated pairs; the rest is spread on (0, 1] by its rank. ``corr_v``
therefore controls the confounding between vagueness and strength difference; the
realised correlation between v and |theta_i - theta_j| is reported.

Generators: "sequential" (the proposed model, sequential form, with the strength term g
given by c1 and c2; c1 = c2 = 0 means no strength-dependent ties) or "mixture" (the alternative, with
kappa = eta and psi = 0.5, so that both generators have the same scale for the effect).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import kendalltau, rankdata

from . import config as C, model as M


@dataclass
class Design:
    n_scenes: int = 40
    n_items: int = 6
    n_judges: int = 200
    votes_per_pair: int = 25
    eta: float = 1.0
    tau: float = 0.3
    corr_v: float = 0.3
    generator: str = "sequential"
    nu0: float = 0.15
    gamma: float = 1.0
    p_zero: float = 0.3
    c1: float = 0.0               # strength term g of the generator (0, 0: no strength-dependent ties)
    c2: float = 0.0


def simulate(design: Design, rng: np.random.Generator) -> tuple:
    """Generate one dataset; returns (D, truth)."""
    d = design
    n = d.n_scenes * d.n_items
    theta = rng.normal(0, 1, n)
    theta -= np.repeat(theta.reshape(d.n_scenes, d.n_items).mean(1), d.n_items)
    pairs = []
    for s in range(d.n_scenes):
        base = s * d.n_items
        for i in range(d.n_items):
            for j in range(i + 1, d.n_items):
                pairs.append((base + i, base + j) if rng.uniform() < 0.5 else (base + j, base + i))
    pairs = np.array(pairs)
    gap = np.abs(theta[pairs[:, 0]] - theta[pairs[:, 1]])
    close = -(gap - gap.mean()) / gap.std()
    latent = d.corr_v * close + np.sqrt(1 - d.corr_v ** 2) * rng.normal(size=len(pairs))
    u = rankdata(latent) / len(latent)
    v = np.clip((u - d.p_zero) / (1 - d.p_zero), 0, 1)
    dom = (v == 0).astype(float)

    left = np.repeat(pairs[:, 0], d.votes_per_pair)
    right = np.repeat(pairs[:, 1], d.votes_per_pair)
    pair_of_vote = np.repeat(np.arange(len(pairs)), d.votes_per_pair)
    judge = np.concatenate([rng.choice(d.n_judges, d.votes_per_pair, replace=False) for _ in pairs])
    beta = np.exp(d.tau * rng.normal(size=d.n_judges))[judge]
    tl, tr, vv = theta[left], theta[right], v[pair_of_vote]
    def sequential(log_nu):
        # tie stage free of beta (Davidson–Beaver with beta = 1), then the direction
        dd = tl - tr
        log_nu = log_nu + sum(c * (1 - np.exp(-(dd / s) ** 2))
                              for c, s in zip((d.c1, d.c2), C.STRENGTH_SCALES))
        S = np.column_stack([np.log(d.gamma) + 0.5 * dd, -0.5 * dd, log_nu])
        Q = np.exp(S - S.max(1, keepdims=True))
        Q /= Q.sum(1, keepdims=True)
        sig = 1 / (1 + np.exp(-(np.log(d.gamma) + beta * dd)))
        no_tie = Q[:, 0] + Q[:, 1]
        return np.column_stack([no_tie * sig, no_tie * (1 - sig), Q[:, 2]])

    if d.generator == "sequential":
        P = sequential(np.log(d.nu0) + d.eta * vv)
    elif d.generator == "mixture":
        P = sequential(np.full(len(vv), np.log(d.nu0)))
        lam = -np.expm1(-d.eta * vv)[:, None]
        P = (1 - lam) * P + lam * np.array([0.25, 0.25, 0.5])[None, :]
    else:
        raise ValueError(d.generator)
    y = (rng.uniform(size=len(P))[:, None] > np.cumsum(P, 1)).sum(1).astype(np.int8)
    used, judge = np.unique(judge, return_inverse=True)
    D = {"left": left, "right": right, "y": y, "judge": judge, "v": vv, "dom": dom[pair_of_vote],
         "n_items": n, "n_judges": len(used), "item_group": np.arange(n) // d.n_items,
         "log_gamma": float(np.log(d.gamma))}
    truth = {"theta": theta, "realised_corr_v_gap": float(np.corrcoef(v, gap)[0, 1])}
    return D, truth


def mean_kendall(theta_true, theta_hat, n_items) -> float:
    """Mean Kendall tau between true and estimated strengths within scenes."""
    t = theta_true.reshape(-1, n_items)
    h = theta_hat.reshape(-1, n_items)
    return float(np.nanmean([kendalltau(a, b)[0] for a, b in zip(t, h)]))


def replicate(design: Design, seed: int, with_se: bool = False, with_mixture: bool = False) -> dict:
    """Fit the competing models to one simulated dataset and return the metrics."""
    rng = np.random.default_rng(seed)
    D, truth = simulate(design, rng)
    db = M.fit(M.DAVIDSON_BEAVER, D)
    prop = M.fit(M.PROPOSED, D, base=db)
    null = M.fit(M.PROPOSED_NULL, D, base=prop)
    test = M.lr_test(prop, null)
    out = {**asdict(design), "seed": seed, **truth, "theta": None,
           "eta_hat": test["estimate"], "LR": test["LR"], "p_one_sided": test["p_one_sided"],
           "tau_hat": float(np.exp(prop.globals()["log_tau"])),
           "kendall_db": mean_kendall(truth["theta"], db.theta(), design.n_items),
           "kendall_proposed": mean_kendall(truth["theta"], prop.theta(), design.n_items),
           "loglik_db": db.loglik, "loglik_proposed": prop.loglik,
           "seconds_db": db.seconds, "seconds_proposed": prop.seconds, "seconds_null": null.seconds,
           "iterations_db": db.iterations, "iterations_proposed": prop.iterations}
    if with_se:
        se = M.profile_se(prop, D, "eta")
        out.update({"eta_se": se["se"], "eta_ci_low": se["ci"][0], "eta_ci_high": se["ci"][1]})
    if with_mixture:
        mix = M.fit(M.MIXTURE, D, base=db)
        out.update({"loglik_mixture": mix.loglik, "seconds_mixture": mix.seconds,
                    "kappa_hat": float(np.exp(mix.globals()["log_kappa"]))})
    out.pop("theta")
    return out

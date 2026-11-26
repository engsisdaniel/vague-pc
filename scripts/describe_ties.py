"""Descriptive analysis of ties by vagueness and equivalence on the dimensions (RQ1).

Tie rates of the votes on real pairs by bins of the vagueness index v_ij and of p0_ij,
the share of precisifications in which the two items are indistinguishable, and a
logistic approximation of the tie event: logit P(tie) on the strength-difference basis
of g, v_ij and p0_ij. Standard errors are clustered by scene. The logistic model ignores
judges and does not re-estimate the strengths; it gauges directions and orders of
magnitude and does not replace the model fits (step rq1d of run_analysis.py).

Direction of the answer (premise P4). Among votes without a tie, the share won by the
weaker item (by the strengths below) is tabulated by bins of v_ij and of the strength
difference, and a logistic model of "left wins" on log gamma, d = theta_left -
theta_right and the interaction d * v_ij (and d * p0_ij) is fitted. In the proposed
model the direction does not depend on v_ij, so the interaction is zero; in the
mixture alternative a vague pair is sometimes answered at random, which pulls the
direction towards one half and makes the interaction negative. Strengths are
estimated from the same votes, so the check compares pairs at the same estimated
strength difference rather than testing the strengths themselves.

Strengths come from the fitted proposed model (results/<group>/fits/proposed.npz) when
it exists, and otherwise from the Davidson–Beaver model, which is fitted in a few
minutes and stored. The second case is the descriptive check of the low-accuracy group:
it shows whether the direction of the effect of vagueness on ties is the same as in
the main group without the cost of the full model fits.

Usage
-----
    python scripts/describe_ties.py                        # main group
    python scripts/describe_ties.py --group low_accuracy   # descriptive check of judge selection

    python scripts/describe_ties.py --strengths davidson_beaver   # same strengths in both groups

Writes ties_by_p0_v.csv, ties_logit.json and direction_by_v.csv to results/<group>/ (with the suffix
_db_strengths when the strengths come from Davidson–Beaver); the JSON records which
model the strengths come from.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_analysis import Analysis  # noqa: E402
from vaguepc import config as C, model as M  # noqa: E402

V_BINS = [-1e-9, 0.0, 0.1, 0.3, 0.6, 1.0]
P0_BINS = [-1e-9, 0.01, 0.05, 0.15, 0.4, 1.0]


def logistic(y, X, cluster=None, iterations=50, offset=0.0):
    """Maximum likelihood logistic regression by Newton's method (optional fixed offset).

    Returns coefficients, model-based and cluster-robust standard errors, log-likelihood.
    """
    X = np.column_stack([np.ones(len(y)), X])
    b = np.zeros(X.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-(X @ b + offset)))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-(X @ b + offset)))
    H = X.T @ (X * (p * (1 - p))[:, None])
    Hinv = np.linalg.inv(H)
    out = {"coef": b.tolist(), "se": np.sqrt(np.diag(Hinv)).tolist(),
           "loglik": float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))}
    if cluster is not None:
        S = pd.DataFrame(X * (y - p)[:, None]).groupby(cluster).sum().values
        out["se_cluster"] = np.sqrt(np.diag(Hinv @ (S.T @ S) @ Hinv)).tolist()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default=C.GROUP_MAIN, choices=[C.GROUP_MAIN, C.GROUP_LOW_ACCURACY])
    ap.add_argument("--strengths", default="auto", choices=["auto", "davidson_beaver"],
                    help="auto: proposed model if fitted, else Davidson–Beaver; davidson_beaver: always "
                         "Davidson–Beaver, for a like-for-like comparison between groups")
    a = ap.parse_args()
    an = Analysis(a.group, None, verbose=False, quiet_setup=True)
    D = an.D
    proposed = an.out / "fits" / "proposed.npz"
    if proposed.exists() and a.strengths == "auto":
        theta, source = M.load_fit(M.PROPOSED, D, proposed).theta(), "proposed"
    else:
        theta, source = an.get_fit(M.DAVIDSON_BEAVER).theta(), "davidson_beaver"
    d = theta[D["left"]] - theta[D["right"]]
    gap = np.abs(d)
    tie = (D["y"] == 2).astype(float)
    v, p0 = D["v"], D["p0"]
    df = pd.DataFrame({"tie": tie, "v": v, "p0": p0,
                       "v_bin": pd.cut(v, V_BINS), "p0_bin": pd.cut(p0, P0_BINS)})
    table = (df.groupby(["p0_bin", "v_bin"], observed=True).tie.agg(["mean", "size"])
             .rename(columns={"mean": "tie_rate", "size": "votes"}).reset_index())
    suffix = "" if source == "proposed" else "_db_strengths"
    table.to_csv(an.out / f"ties_by_p0_v{suffix}.csv", index=False)

    basis = [1 - np.exp(-(d / s) ** 2) for s in C.STRENGTH_SCALES]
    scene = D["item_group"][D["left"]]
    models = {"gap": basis, "gap+v": basis + [v], "gap+p0": basis + [p0], "gap+v+p0": basis + [v, p0]}
    res = {"group": a.group, "strengths_from": source, "n_votes": int(len(tie)), "tie_rate": float(tie.mean()),
           "corr_v_p0": float(np.corrcoef(v, p0)[0, 1]),
           "corr_v_gap": float(np.corrcoef(v, gap)[0, 1]),
           "corr_p0_gap": float(np.corrcoef(p0, gap)[0, 1]),
           "p0_quantiles_10_50_90": np.quantile(p0, [0.1, 0.5, 0.9]).tolist(),
           "tie_rate_by_v": df.groupby("v_bin", observed=True).tie.mean().to_dict(),
           "tie_rate_by_p0": df.groupby("p0_bin", observed=True).tie.mean().to_dict(),
           "logistic": {}}
    names = {"gap": ["b1", "b2"], "gap+v": ["b1", "b2", "v"], "gap+p0": ["b1", "b2", "p0"],
             "gap+v+p0": ["b1", "b2", "v", "p0"]}
    for k, X in models.items():
        r = logistic(tie, np.column_stack(X), cluster=scene)
        res["logistic"][k] = {"terms": ["intercept"] + names[k], **r}
    # direction of the answer among votes without a tie (premise P4; mixture alternative)
    nt = tie == 0
    left_won = (D["y"][nt] == 0).astype(float)
    dn, vn, pn = d[nt], v[nt], p0[nt]
    weaker_won = np.where(dn >= 0, 1 - left_won, left_won)
    gap_edges = np.quantile(np.abs(dn), [0, 0.25, 0.5, 0.75, 1.0])
    dfd = pd.DataFrame({"weaker_won": weaker_won, "v_bin": pd.cut(vn, V_BINS),
                        "gap_bin": pd.cut(np.abs(dn), gap_edges, include_lowest=True)})
    direction = (dfd.groupby(["gap_bin", "v_bin"], observed=True).weaker_won.agg(["mean", "size"])
                 .rename(columns={"mean": "weaker_win_rate", "size": "votes"}).reset_index())
    direction.to_csv(an.out / f"direction_by_v{suffix}.csv", index=False)
    lg = D["log_gamma"] if D["log_gamma"] is not None else 0.0
    sn = scene[nt]
    res["direction"] = {"note": "logit P(left wins | no tie) with offset log gamma; coefficients: "
                                "intercept, d, d*v, d*p0",
                        "n_votes": int(nt.sum()),
                        "weaker_win_rate_by_v": dfd.groupby("v_bin", observed=True).weaker_won.mean()
                        .rename(index=str).to_dict()}
    for k, X in {"d": [dn], "d+dv": [dn, dn * vn], "d+dv+dp0": [dn, dn * vn, dn * pn]}.items():
        r = logistic(left_won, np.column_stack(X), cluster=sn, offset=lg)
        res["direction"][k] = {"terms": ["intercept", "d", "d*v", "d*p0"][:1 + len(X)], **r}
    res["tie_rate_by_v"] = {str(k): float(x) for k, x in res["tie_rate_by_v"].items()}
    res["tie_rate_by_p0"] = {str(k): float(x) for k, x in res["tie_rate_by_p0"].items()}
    (an.out / f"ties_logit{suffix}.json").write_text(json.dumps(res, indent=2))
    print(table.to_string(index=False))
    for k, r in res["logistic"].items():
        print(f"{k:9s} loglik {r['loglik']:.1f}  " +
              "  ".join(f"{t} {c:.3f} ({s:.3f})" for t, c, s in zip(r["terms"], r["coef"], r["se_cluster"])))
    print(direction.to_string(index=False))
    for k in ("d", "d+dv", "d+dv+dp0"):
        r = res["direction"][k]
        print(f"direction {k:9s} loglik {r['loglik']:.1f}  " +
              "  ".join(f"{t} {c:.3f} ({s:.3f})" for t, c, s in zip(r["terms"], r["coef"], r["se_cluster"])))


if __name__ == "__main__":
    main()

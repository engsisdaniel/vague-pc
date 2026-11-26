"""Check how close the stored fits are to their optima, before trusting likelihood ratios.

Two checks, on the group's fits/ folder:

1. Each main fit is re-evaluated after the quadrature centres are moved to the posterior
   modes at its parameters (several Newton steps). During a fit the centres move only a
   little at each accepted iterate, so the stored log-likelihood may carry a small
   centre-dependent error.
2. Every null model (eta = 0) is a special case of its alternative, and with eta = 0 the
   vagueness index drops out. Setting eta = 0 (and delta = 0) in any fitted alternative,
   including the sensitivity variants, gives a valid point of the null model. If one of
   these points has a higher log-likelihood than the stored null fit, the stored null
   stopped short of its optimum and the likelihood ratios that use it are inflated.

Usage
-----
    python scripts/check_convergence.py [--group main] [--iterations 6]

Writes convergence_check.json to results/<group>/ and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_analysis import Analysis  # noqa: E402
from vaguepc import config as C, model as M  # noqa: E402


def evaluate(spec, D, z, iterations, overrides=None):
    """Log-likelihood under ``spec`` at the stored parameters of ``z`` (an npz of a fit),
    with globals replaced by ``overrides``, before and after re-centring the quadrature."""
    names, par = list(z["names"]), z["par"]
    n = len(par) - len(names)
    g = dict(zip(names, par[n:]))
    g.update(overrides or {})
    m = M.Model(spec, D, n_nodes=int(z["n_nodes"]))
    x = np.concatenate([par[:n], [g[k] for k in m.names]])
    if len(z["centre"]) == m.J:
        m.centre, m.scale = z["centre"].copy(), z["scale"].copy()
    before = float(m.judge_loglik(x)[0].sum())
    m.update_centres(x, iterations=iterations)
    after = float(m.judge_loglik(x)[0].sum())
    return before, after


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default=C.GROUP_MAIN, choices=[C.GROUP_MAIN, C.GROUP_LOW_ACCURACY])
    ap.add_argument("--iterations", type=int, default=6, help="Newton steps when re-centring")
    a = ap.parse_args()
    an = Analysis(a.group, None, verbose=False, quiet_setup=True)
    D, fits = an.D, an.out / "fits"
    out = {"main_fits": {}, "null_points": {}}
    t0 = time.time()

    specs = {"proposed": M.PROPOSED, "proposed_eta0": M.PROPOSED_NULL,
             "restricted": M.RESTRICTED, "restricted_eta0": M.RESTRICTED_NULL}
    for name, spec in specs.items():
        z = np.load(fits / f"{name}.npz")
        before, after = evaluate(spec, D, z, a.iterations)
        out["main_fits"][name] = {"stored": float(z["loglik"]), "recomputed": before, "recentred": after}
        print(f"{name:28s} stored {float(z['loglik']):.1f}  recentred {after:.1f}  ({time.time() - t0:.0f} s)",
              flush=True)

    families = {"proposed_eta0": (M.PROPOSED_NULL, ["proposed", "penumbral"] +
                                  sorted(p.stem for p in fits.glob("rq5_*.npz") if ".partial" not in p.name)),
                "restricted_eta0": (M.RESTRICTED_NULL, ["restricted"])}
    for null_name, (spec, sources) in families.items():
        stored = out["main_fits"][null_name]["recentred"]
        rows = {}
        for src in sources:
            path = fits / f"{src}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            _, after = evaluate(spec, D, z, a.iterations, overrides={"eta": 0.0, "delta": 0.0})
            rows[src] = {"null_loglik_at_point": after, "minus_stored_null": after - stored}
            print(f"  {null_name} at {src:26s} {after:.1f}  (stored null {stored:.1f}, "
                  f"difference {after - stored:+.1f})  ({time.time() - t0:.0f} s)", flush=True)
        best = max(rows.items(), key=lambda kv: kv[1]["null_loglik_at_point"]) if rows else None
        out["null_points"][null_name] = {"stored_recentred": stored, "points": rows,
                                         "best_source": best[0] if best else None,
                                         "best_gap": best[1]["minus_stored_null"] if best else None}
    (an.out / "convergence_check.json").write_text(json.dumps(out, indent=2))
    for null_name, r in out["null_points"].items():
        flag = "UNDER-CONVERGED" if r["best_gap"] is not None and r["best_gap"] > 1.0 else "ok"
        print(f"{null_name}: best point from {r['best_source']} is {r['best_gap']:+.1f} above the stored null [{flag}]")


if __name__ == "__main__":
    main()

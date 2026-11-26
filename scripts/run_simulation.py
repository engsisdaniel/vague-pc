"""Simulation study (RQ1 size and power, RQ6 ranking recovery, misspecification).

Runs the factorial design below, one row per replication, and summarises each cell.
Rows are appended to results/simulation/replications.csv, so an interrupted run can be
resumed: replications already present are skipped. Each row records the running time
and iterations of the fits; environment.json describes the machine.

Usage
-----
    python scripts/run_simulation.py --reps 100 --jobs 4 --se --mixture
    python scripts/run_simulation.py --quick                  # small smoke test
    python scripts/run_simulation.py --summarise              # summary of existing rows

Design (72 cells): size of the data (small: 6 items per scene, 50 judges, 10 votes per
pair; large: 12 items, 200 judges, 25 votes per pair); strength term g of the generator
(none, with nu0 = 0.15; the values estimated on the main REPID group, c1 = -6.32,
c2 = 5.37 and nu0 = 3.17), so that
ranking recovery is measured both where g is superfluous and where ties depend on
strength as in the data; eta (0, 0.5, 1.0); correlation
between vagueness and closeness of strengths (0, 0.3, 0.6); generator (sequential,
mixture); tau fixed at 0.3. Items, judges and votes per pair are combined into one size
factor, because their separate effects are not among the questions of the study.

Summary per cell: bias and RMSE of eta, rejection rate of the one-sided test (eta > 0)
and of the two-sided test (eta != 0), coverage of the profile interval, ranking recovery
(Kendall tau) and the non-inferiority of the proposed model against Davidson–Beaver with
margin config.RQ6_MARGIN.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import config as C, environment, simulation as S  # noqa: E402

SIZES = {"small": {"n_items": 6, "n_judges": 50, "votes_per_pair": 10},
         "large": {"n_items": 12, "n_judges": 200, "votes_per_pair": 25}}
# strength term of the generator: none, or the values estimated on the main REPID group
# (the baseline nu0 goes with g: the REPID estimate 3.17 belongs to the estimated g)
STRENGTH_TERMS = {"none": {"c1": 0.0, "c2": 0.0, "nu0": 0.15},
                  "empirical": {"c1": -6.32, "c2": 5.37, "nu0": 3.17}}
FACTORS = {"size": ["small", "large"], "strength_term": ["none", "empirical"], "eta": [0.0, 0.5, 1.0],
           "tau": [0.3], "corr_v": [0.0, 0.3, 0.6], "generator": ["sequential", "mixture"]}
QUICK = {"size": ["small"], "strength_term": ["none", "empirical"], "eta": [1.0], "tau": [0.3],
         "corr_v": [0.3], "generator": ["sequential"]}
OUT = C.RESULTS_DIR / "simulation"
CELL_KEYS = ["n_items", "n_judges", "votes_per_pair", "c1", "c2", "nu0", "eta", "tau", "corr_v", "generator"]


def cells(factors, n_scenes):
    for values in itertools.product(*factors.values()):
        level = dict(zip(factors, values))
        yield S.Design(n_scenes=n_scenes, **SIZES[level.pop("size")],
                       **STRENGTH_TERMS[level.pop("strength_term")], **level)


def _run(args):
    design, seed, with_se, with_mixture = args
    try:
        return S.replicate(design, seed, with_se=with_se, with_mixture=with_mixture)
    except Exception as exc:          # keep the run going; failures are recorded
        return {**asdict(design), "seed": seed, "error": repr(exc)}


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-cell bias and RMSE of eta, rejection rate, coverage and ranking recovery."""
    ok = rows[rows.get("error").isna()] if "error" in rows else rows
    out = []
    for key, g in ok.groupby(CELL_KEYS):
        eta = g["eta"].iloc[0]
        rec = dict(zip(CELL_KEYS, key))
        rec.update({"reps": len(g), "eta_mean": g.eta_hat.mean(), "bias": g.eta_hat.mean() - eta,
                    "rmse": float(np.sqrt(((g.eta_hat - eta) ** 2).mean())),
                    "reject_rate": float((g.p_one_sided < C.ALPHA).mean()),
                    "kendall_db": g.kendall_db.mean(), "kendall_proposed": g.kendall_proposed.mean(),
                    "kendall_diff": (g.kendall_proposed - g.kendall_db).mean(),
                    "kendall_diff_se": (g.kendall_proposed - g.kendall_db).std(ddof=1) / np.sqrt(len(g)),
                    "realised_corr_v_gap": g.realised_corr_v_gap.mean(),
                    "seconds_db_mean": g.seconds_db.mean() if "seconds_db" in g else np.nan,
                    "seconds_proposed_mean": g.seconds_proposed.mean() if "seconds_proposed" in g else np.nan})
        rec["reject_rate_mc_se"] = float(np.sqrt(rec["reject_rate"] * (1 - rec["reject_rate"]) / len(g)))
        rec["reject_rate_two_sided"] = float((chi2.sf(g.LR, 1) < C.ALPHA).mean())
        # non-inferiority: lower 95% bound of the mean Kendall difference above -margin
        rec["kendall_diff_lower95"] = rec["kendall_diff"] - 1.96 * rec["kendall_diff_se"]
        rec["non_inferior"] = bool(rec["kendall_diff_lower95"] > -C.RQ6_MARGIN)
        if "eta_ci_low" in g:
            rec["coverage"] = float(((g.eta_ci_low <= eta) & (eta <= g.eta_ci_high)).mean())
        if "loglik_mixture" in g:
            rec["mixture_preferred"] = float((g.loglik_mixture > g.loglik_proposed).mean())
        out.append(rec)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=100, help="replications per cell")
    ap.add_argument("--scenes", type=int, default=40, help="scenes per simulated dataset")
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes")
    ap.add_argument("--se", action="store_true", help="profile standard errors (coverage)")
    ap.add_argument("--mixture", action="store_true", help="also fit the mixture model")
    ap.add_argument("--quick", action="store_true", help="small smoke test (2 cells, 3 reps)")
    ap.add_argument("--summarise", action="store_true", help="only summarise existing rows")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "environment.json", "w") as fh:
        json.dump({**environment.describe(), "jobs": a.jobs}, fh, indent=2)
    path = OUT / ("replications_quick.csv" if a.quick else "replications.csv")
    if not a.summarise:
        factors, reps = (QUICK, 3) if a.quick else (FACTORS, a.reps)
        done = set()
        if path.exists():
            prev = pd.read_csv(path)
            done = set(map(tuple, prev[CELL_KEYS + ["seed"]].astype(str).values))
        tasks = []
        for c_idx, design in enumerate(cells(factors, a.scenes)):
            for r in range(reps):
                seed = C.SEED + 10_000 * c_idx + r
                key = tuple(str(x) for x in [getattr(design, k) for k in CELL_KEYS] + [seed])
                if key not in done:
                    tasks.append((design, seed, a.se, a.mixture))
        print(f"{len(tasks)} replications to run")
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            futures = [pool.submit(_run, t) for t in tasks]
            for k, f in enumerate(as_completed(futures), 1):
                row = pd.DataFrame([f.result()])
                row.to_csv(path, mode="a", header=not path.exists(), index=False)
                if k % 10 == 0 or k == len(tasks):
                    print(f"  {k}/{len(tasks)} done", flush=True)
    rows = pd.read_csv(path)
    summary = summarise(rows)
    summary.to_csv(path.with_name(path.stem.replace("replications", "summary") + ".csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

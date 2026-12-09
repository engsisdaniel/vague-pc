"""Empirical analysis of REPID: research questions RQ1 to RQ5.

Usage
-----
    python scripts/run_analysis.py --steps all
    python scripts/run_analysis.py --steps rq1 --group low_accuracy     # sensitivity to judge selection
    python scripts/run_analysis.py --steps rq1,rq4 --scenes 300          # quick run on a subsample

Steps
-----
index  vagueness index for every observed pair and descriptive statistics.
rq1    effect of vagueness on the tie propensity (eta > 0): Davidson–Beaver, restricted
       model (g = 0) and its null (eta = 0), proposed model (with the strength term g)
       and its null, and the gamma = 1 check of the proposed model. Optional profile
       standard error of eta in the proposed model (--se); the restricted model is a
       comparison and gets only its estimate and likelihood ratio.
rq2    out-of-sample log score by judge for Davidson–Beaver, the restricted model and the
       proposed model (also produces the RQ3 tie scores and calibration).
rq2c   competitors for RQ2: three tie mechanisms (Davidson–Beaver, strength-dependent ties
       of Glickman, 2025, and the Rao–Kupper threshold), each without and with the
       vagueness term eta * v_ij, all without judge sharpness. Fits on all the data with
       the two-sided likelihood ratio test of eta within each mechanism, and
       cross-validation with the same folds of judges as rq2. With --with-proposed the
       proposed model is cross-validated again in the same run (slow), so that its
       difference to each competitor gets a standard error across judges.
refine bring the nested pairs of RQ1 to their optima: refit the proposed null from the
       best eta = 0 point of any stored fit, then cross-refit each pair (use --refine).
rq1d   diagnostic of RQ1: the proposed model with the term zeta * p0_ij (equivalence on
       the dimensions) and its null (eta = 0), to check whether eta is explained by the
       association between vagueness and equivalence. Optional profile standard errors.
rq4    penumbral test: shift delta of the tie propensity of dominated pairs, with an
       equivalence test against the margin in config.DELTA_MARGIN.
rq5    sensitivity of eta to the residual choices (tolerance, membership transform,
       admissible weights, dimensions, link).

On macOS, prevent sleep during long runs with ``caffeinate -i python scripts/run_analysis.py ...``.
Progress of each fit is printed every 25 objective evaluations (use --quiet to silence it).
An interrupted fit resumes from fits/<name>.partial.npz.

Outputs go to results/<group>[_<n>scenes]/ as JSON and CSV files; fits are stored in
fits/ and reused as warm starts by later steps. environment.json describes the machine
and library versions; timings.json records the running time (seconds) of the data
preparation, the vagueness index, every fit and every step. The time of a fit loaded
from fits/ is the time of its original run; fit summaries in the JSON outputs also
report iterations and objective evaluations.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import config as C, data, environment, evaluation as E, model as M, vagueness as V  # noqa: E402


def _dump(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=float)


class Analysis:
    def __init__(self, group: str, n_scenes: int | None, verbose: bool, min_votes: int = 0,
                 n_nodes: int = C.N_NODES, n_folds: int = C.N_FOLDS, jobs: int = 1,
                 quiet_setup: bool = False, refine: bool = False):
        self.group, self.verbose, self.n_nodes, self.n_folds = group, verbose, n_nodes, n_folds
        self.refine = refine                      # cross-refit nested pairs (see get_nested)
        self.n_scenes, self.min_votes, self.jobs = n_scenes, min_votes, jobs
        self.record_timings = not quiet_setup     # worker processes do not write timings.json
        tag = group + (f"_{n_scenes}scenes" if n_scenes else "") + (f"_min{min_votes}" if min_votes else "")
        self.out = C.RESULTS_DIR / tag
        (self.out / "fits").mkdir(parents=True, exist_ok=True)
        self.timings_path = self.out / "timings.json"
        self.timings = json.load(open(self.timings_path)) if self.timings_path.exists() else {}
        if not quiet_setup:
            _dump({**environment.describe(), "n_nodes": n_nodes, "jobs": jobs}, self.out / "environment.json")
        t = time.time()
        self.ds = data.build(group, n_scenes, min_votes=min_votes)
        self.log_gamma = data.log_gamma(self.ds)
        t_index = time.time()
        self.table = V.compute(self.ds)
        self.D = M.model_data(V.attach(self.ds, self.table), self.log_gamma)
        self.record("data", t_index - t)
        self.record("vagueness_index", time.time() - t_index)
        self._log(f"data and index ready in {time.time() - t:.0f} s: {len(self.D['y'])} votes, "
                  f"{self.D['n_judges']} judges, {len(self.ds['scenes'])} scenes")

    def record(self, key, seconds):
        """Store a running time (seconds) in timings.json (main process only)."""
        if not self.record_timings:
            return
        self.timings[key] = float(seconds)
        _dump(self.timings, self.timings_path)

    def _log(self, msg):
        print(f"[{self.group}] {msg}", flush=True)

    def get_fit(self, spec, base=None, D=None, tag=None, refit=False):
        """Fit a spec, or load it from fits/ if present (unless refit).

        While fitting, the solution after each L-BFGS-B run is saved to
        fits/<name>.partial.npz; an interrupted fit restarts from it.
        """
        D = self.D if D is None else D
        name = tag or spec.name
        path = self.out / "fits" / f"{name}.npz"
        partial = self.out / "fits" / f"{name}.partial.npz"
        if path.exists() and not refit:
            return M.load_fit(spec, D, path)
        if partial.exists():
            self._log(f"resuming {name} from {partial.name}")
            base = M.load_fit(spec, D, partial)
        t = time.time()
        self._log(f"fitting {name} ...")
        f = M.fit(spec, D, base=base, n_nodes=self.n_nodes, verbose=self.verbose, checkpoint=partial)
        M.save_fit(f, path)
        try:
            partial.unlink(missing_ok=True)
        except OSError:                          # read-only or sandboxed folder: harmless
            pass
        self.record(f"fit:{name}", f.seconds)
        self._log(f"fitted {tag or spec.name} in {time.time() - t:.0f} s (loglik {f.loglik:.1f}, "
                  f"converged {f.success}, max gradient {f.grad_max:.1e})")
        return f

    def improve(self, spec, current, base, D=None, tag=None):
        """Refit ``spec`` from ``base``; keep (and store) the result only if it improves on
        ``current``."""
        D = self.D if D is None else D
        name = tag or spec.name
        t = time.time()
        self._log(f"refining {name} ...")
        f = M.fit(spec, D, base=base, n_nodes=self.n_nodes, verbose=self.verbose)
        gain = f.loglik - current.loglik
        self._log(f"refined {name} in {time.time() - t:.0f} s: log-likelihood {gain:+.2f}")
        if gain > 1e-3:
            M.save_fit(f, self.out / "fits" / f"{name}.npz")
            self.record(f"refine:{name}", f.seconds)
            return f
        return current

    def get_nested(self, alt_spec, null_spec, base, D=None, tag="", refine=None):
        """Alternative and null fits with loglik(alternative) >= loglik(null).

        The null is a special case of the alternative, so a null with higher likelihood
        means the alternative stopped short of its optimum; it is then refitted from the
        null solution. With ``self.refine``, the pair is also cross-refitted (null from the
        alternative, alternative from the null) until neither improves by 0.5, because
        the likelihood ratio needs both fits at their optima. ``refine=False`` skips the
        cross-refits for a pair whose likelihood ratio is far from any decision (the
        restricted model, a comparison only).
        """
        alt = self.get_fit(alt_spec, base=base, D=D, tag=alt_spec.name + tag)
        null = self.get_fit(null_spec, base=alt if np.isfinite(alt.loglik) else base, D=D,
                            tag=null_spec.name + tag)
        for _ in range(2):
            if not np.isfinite(null.loglik) and np.isfinite(alt.loglik):
                self._log(f"{null_spec.name}{tag}: failed; refitting from the alternative")
                null = self.get_fit(null_spec, base=alt, D=D, tag=null_spec.name + tag, refit=True)
            elif not np.isfinite(alt.loglik) or alt.loglik < null.loglik - 1e-6:
                self._log(f"{alt_spec.name}{tag}: failed or below the null; refitting from the null")
                alt = self.get_fit(alt_spec, base=null, D=D, tag=alt_spec.name + tag, refit=True)
            else:
                break
        if not (np.isfinite(alt.loglik) and np.isfinite(null.loglik)):
            raise RuntimeError(f"{alt_spec.name}{tag}: fit failed (non-finite log-likelihood)")
        if self.refine if refine is None else refine:
            for cycle in range(C.REFINE_CYCLES):
                null2 = self.improve(null_spec, null, base=alt, D=D, tag=null_spec.name + tag)
                alt2 = self.improve(alt_spec, alt, base=null2, D=D, tag=alt_spec.name + tag)
                gain = (null2.loglik - null.loglik) + (alt2.loglik - alt.loglik)
                alt, null = alt2, null2
                self._log(f"{alt_spec.name}{tag}: cycle {cycle + 1}, gain {gain:.2f}, "
                          f"LR {2 * (alt.loglik - null.loglik):.2f}")
                if gain < 0.5:
                    break
        return alt, null

    def refine_step(self):
        """Bring the main nested pairs to their optima before the tests.

        Setting eta = 0 (and delta = 0) in any stored fit of the proposed family gives a
        valid point of the proposed null; the null is first refitted from the best such
        point (see scripts/check_convergence.py), then each pair is cross-refitted.
        """
        db = self.get_fit(M.DAVIDSON_BEAVER)
        res_, null_r = self.get_nested(M.RESTRICTED, M.RESTRICTED_NULL, base=db, refine=False)
        prop = self.get_fit(M.PROPOSED, base=res_)
        null = self.get_fit(M.PROPOSED_NULL, base=prop)
        fits = self.out / "fits"
        cands = [(M.PROPOSED, p) for p in sorted(fits.glob("rq5_*.npz")) if ".partial" not in p.name]
        cands += [(M.PENUMBRAL, fits / "penumbral.npz"), (M.PROPOSED, fits / "proposed.npz")]
        evaluator = M.Model(M.PROPOSED_NULL, self.D, n_nodes=self.n_nodes)
        best, best_ll = None, null.loglik
        for spec, path in cands:
            if not path.exists():
                continue
            f = M.load_fit(spec, self.D, path)
            g = {**f.globals(), "eta": 0.0}
            x = np.concatenate([f.theta(), [g[k] for k in evaluator.names]])
            evaluator.centre, evaluator.scale = f.model.centre.copy(), f.model.scale.copy()
            evaluator.update_centres(x, iterations=6)
            ll = float(evaluator.judge_loglik(x)[0].sum())
            self._log(f"null at {path.stem}: {ll:.1f} (stored null {null.loglik:.1f})")
            if ll > best_ll:
                best, best_ll = f, ll
        if best is not None:
            null = self.improve(M.PROPOSED_NULL, null, base=best)
        prop, null = self.get_nested(M.PROPOSED, M.PROPOSED_NULL, base=res_)
        res = {"restricted": {"alt": res_.loglik, "null": null_r.loglik, "LR": 2 * (res_.loglik - null_r.loglik)},
               "proposed": {"alt": prop.loglik, "null": null.loglik, "LR": 2 * (prop.loglik - null.loglik)}}
        _dump(res, self.out / "refine.json")
        return res

    # ------------------------------------------------------------------ steps
    def index(self):
        t = self.table
        items = self.ds["items"]
        res = {
            "n_pairs": len(t), "share_vague": float((t.v > 0).mean()), "mean_v": float(t.v.mean()),
            "share_dominated": float(t.dominated.mean()), "share_equivalent": float(t.equivalent.mean()),
            "controls": self.ds["controls"], "log_gamma_controls": data.log_gamma(self.ds, "controls"),
            "corr_lightness_contrast": float(np.corrcoef(items["lightness"], items["std"])[0, 1]),
            "settings": {"epsilon": C.EPSILON, "membership": C.MEMBERSHIP, "weights": C.WEIGHT_SET,
                         "n_weights": C.N_WEIGHTS, "dimensions": C.DIMENSIONS, "gamma_mode": C.GAMMA_MODE},
        }
        db = self.get_fit(M.DAVIDSON_BEAVER)
        th = db.theta()
        gap = np.abs(th[t.left.values] - th[t.right.values])
        res["corr_v_strength_gap"] = float(np.corrcoef(t.v, gap)[0, 1])
        res["corr_p_zero_strength_gap"] = float(np.corrcoef(t.p_zero, gap)[0, 1])
        t.to_csv(self.out / "index_pairs.csv", index=False)
        _dump(res, self.out / "index_summary.json")
        return res

    def profile(self, f, name, D=None):
        """Profile standard error of ``name``; if a profile point beats the fit, the fit
        stopped short of its optimum: it is refitted from that point and the profile is
        recomputed (once). Returns (standard error dict, possibly improved fit)."""
        D = self.D if D is None else D
        for attempt in range(2):
            se, pfits = M.profile_se(f, D, name, return_fits=True)
            if se["at_optimum"] or attempt == 1:
                return se, f
            best = max(pfits, key=lambda x: x.loglik)
            self._log(f"{f.spec.name}: profile point of {name} above the fit; refitting from it")
            f = self.improve(f.spec, f, base=best, D=D)

    def rq1(self, with_se: bool):
        db = self.get_fit(M.DAVIDSON_BEAVER)
        res_, null_r = self.get_nested(M.RESTRICTED, M.RESTRICTED_NULL, base=db, refine=False)
        prop, null = self.get_nested(M.PROPOSED, M.PROPOSED_NULL, base=res_)
        se = {}
        if with_se:                                   # first, as it may improve the fits
            se["se_proposed"], prop = self.profile(prop, "eta")
        res = {"fits": {f.spec.name: {**f.summary(), "quadrature_check": M.quadrature_check(f)}
                        for f in (db, res_, null_r, prop, null)},
               "test_proposed": M.lr_test(prop, null), "test_restricted": M.lr_test(res_, null_r)}
        if C.GAMMA_MODE != "one":                      # check with no order effect
            D1 = dict(self.D, log_gamma=0.0)
            p1, n1 = self.get_nested(M.PROPOSED, M.PROPOSED_NULL, base=prop, D=D1, tag="_gamma1")
            res["test_proposed_gamma1"] = M.lr_test(p1, n1)
        res.update(se)
        _dump(res, self.out / "rq1.json")
        return res

    def rq1d(self, with_se: bool):
        """RQ1 diagnostic: effect of vagueness holding equivalence on the dimensions fixed."""
        db = self.get_fit(M.DAVIDSON_BEAVER)
        prop = self.get_fit(M.PROPOSED, base=self.get_fit(M.RESTRICTED, base=db))
        prop0 = self.get_fit(M.PROPOSED_NULL, base=prop)
        eq, eq0 = self.get_nested(M.EQUIVALENCE, M.EQUIVALENCE_NULL, base=prop)
        if eq.loglik < prop.loglik - 1e-6:          # the proposed model is a special case
            self._log("equivalence: below the proposed model; refitting from it")
            eq = self.improve(M.EQUIVALENCE, eq, base=prop)
            eq, eq0 = self.get_nested(M.EQUIVALENCE, M.EQUIVALENCE_NULL, base=eq)
        se = {}
        if with_se:                                   # first, as it may improve the fit
            se["se_eta"], eq = self.profile(eq, "eta")
            se["se_zeta"], eq = self.profile(eq, "zeta")
        res = {"fits": {f.spec.name: {**f.summary(), "quadrature_check": M.quadrature_check(f)}
                        for f in (eq, eq0)},
               "test_eta_given_p0": M.lr_test(eq, eq0),                      # H0: eta = 0, zeta free
               "test_zeta": M.lr_test(eq, prop, name="zeta"),               # H0: zeta = 0 (proposed)
               "test_zeta_given_eta0": M.lr_test(eq0, prop0, name="zeta"),  # zeta without vagueness
               "corr_v_p0": float(np.corrcoef(self.D["v"], self.D["p0"])[0, 1]),
               "share_votes_p0_positive": float((self.D["p0"] > 0).mean()), **se}
        _dump(res, self.out / "rq1_equivalence.json")
        return res

    def rq2(self):
        db = self.get_fit(M.DAVIDSON_BEAVER)
        res_ = self.get_fit(M.RESTRICTED, base=db)
        prop = self.get_fit(M.PROPOSED, base=res_)
        cv = E.cross_validate(self.D, [M.DAVIDSON_BEAVER, M.RESTRICTED, M.PROPOSED],
                              start={db.spec.name: db, res_.spec.name: res_, prop.spec.name: prop},
                              k=self.n_folds, n_nodes=self.n_nodes, jobs=self.jobs, verbose=self.verbose)
        _dump(cv["summary"], self.out / "rq2_rq3_cross_validation.json")
        for name, p in cv["p_tie"].items():
            E.calibration(p, self.D["y"]).to_csv(self.out / f"rq3_calibration_{name}.csv", index=False)
        return cv["summary"]

    def rq2c(self, with_proposed: bool = False):
        """Competitors for RQ2 (see the module docstring)."""
        from scipy.stats import chi2
        pairs = [(M.DAVIDSON_BEAVER_V, M.DAVIDSON_BEAVER), (M.GLICKMAN_V, M.GLICKMAN),
                 (M.RAO_KUPPER_V, M.RAO_KUPPER)]
        db = self.get_fit(M.DAVIDSON_BEAVER)
        fits, tests = {db.spec.name: db}, {}
        for alt_spec, null_spec in pairs:
            alt, null = self.get_nested(alt_spec, null_spec, base=db, refine=False)
            fits[alt.spec.name], fits[null.spec.name] = alt, null
            lr = max(2 * (alt.loglik - null.loglik), 0.0)
            tests[null_spec.name] = {"eta": float(alt.globals()["eta"]), "LR": float(lr),
                                     "p_two_sided": float(chi2.sf(lr, 1))}
        specs = list(M.COMPETITORS)
        start = {name: f for name, f in fits.items()}
        if with_proposed:
            prop = self.get_fit(M.PROPOSED)
            specs.append(M.PROPOSED)
            start[prop.spec.name] = prop
        cv = E.cross_validate(self.D, specs, start=start, k=self.n_folds, n_nodes=self.n_nodes,
                              jobs=self.jobs, verbose=self.verbose)
        ll, n_votes = cv["judge_loglik"], np.bincount(self.D["judge"], minlength=self.D["n_judges"])

        def delta(a, b):                       # log score of a minus that of b, per vote
            diff = ll[a] - ll[b]
            return {"delta_log_score": float(diff.sum() / n_votes.sum()),
                    "delta_log_score_se": E._ratio_se(diff, n_votes.astype(float))}
        comparisons = {f"{a.name}_vs_{b.name}": delta(a.name, b.name) for a, b in pairs}
        if with_proposed:
            comparisons.update({f"proposed_vs_{s.name}": delta("proposed", s.name)
                                for s in M.COMPETITORS})
        res = {"fits": {n: f.summary() for n, f in fits.items()}, "tests_eta": tests,
               "cross_validation": cv["summary"], "comparisons": comparisons}
        _dump(res, self.out / "rq2_competitors.json")
        np.savez_compressed(self.out / "rq2_competitors_judge_loglik.npz",
                            n_votes=n_votes, **{k: v for k, v in ll.items()})
        for name, p in cv["p_tie"].items():
            E.calibration(p, self.D["y"]).to_csv(self.out / f"rq3_calibration_competitors_{name}.csv", index=False)
        return {"tests_eta": tests, "comparisons": comparisons,
                "log_score": {k: v["log_score"] for k, v in cv["summary"]["models"].items()}}

    def rq4(self):
        res_ = self.get_fit(M.RESTRICTED, base=self.get_fit(M.DAVIDSON_BEAVER))
        prop = self.get_fit(M.PROPOSED, base=res_)
        pen = self.get_fit(M.PENUMBRAL, base=prop)
        if pen.loglik < prop.loglik - 1e-6:          # the proposed model is a special case
            self._log("penumbral: below the proposed model; refitting from it")
            pen = self.get_fit(M.PENUMBRAL, base=prop, refit=True)
        se95, pen = self.profile(pen, "delta")
        z90 = 1.6448536269514722
        lo, hi = se95["estimate"] - z90 * se95["se"], se95["estimate"] + z90 * se95["se"]
        res = {"fit": pen.summary(), "delta": se95, "ci90": [lo, hi], "margin": C.DELTA_MARGIN,
               "equivalent_within_margin": bool(-C.DELTA_MARGIN < lo and hi < C.DELTA_MARGIN),
               "share_dominated_votes": float(self.D["dom"].mean())}
        _dump(res, self.out / "rq4.json")
        return res

    def rq5(self, with_se: bool, jobs: int = 1, only=None):
        """Sensitivity of eta. With ``only`` (variant labels), only those variants are
        (re)computed and their rows replace the ones in an existing rq5_sensitivity.csv."""
        db = self.get_fit(M.DAVIDSON_BEAVER)
        res_ = self.get_fit(M.RESTRICTED, base=db)
        # the main pair was cross-refitted by the refine step; the null does not depend on v
        prop, null = self.get_nested(M.PROPOSED, M.PROPOSED_NULL, base=res_, refine=False)
        variants = self._rq5_variants()
        csv = self.out / "rq5_sensitivity.csv"
        if only:
            unknown = set(only) - {lab for lab, _, _ in variants}
            if unknown:
                raise ValueError(f"unknown rq5 variants: {sorted(unknown)}")
            variants = [v for v in variants if v[0] in only]
            rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
            rows = [r for r in rows if r["variant"] not in only]
        else:
            rows = [{"variant": "main", "share_vague": float((self.table.v > 0).mean()),
                     **self._eta_row(prop, null, self.D, with_se)}]
        settings = (self.group, self.n_scenes, self.min_votes, self.n_nodes, str(self.out), with_se, null.loglik)
        tasks = [(label, kw, transform, settings) for label, kw, transform in variants]
        if jobs > 1:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                results = list(pool.map(_rq5_variant, tasks))
        else:
            results = [_rq5_variant(t, analysis=self, base=prop) for t in tasks]
        for row, seconds in results:
            rows.append(row)
            self.record(f"fit:rq5_{row['variant'].replace('=', '_')}", seconds)
            self._log(f"rq5 {row['variant']}: eta = {row['eta']:.3f}")
        order = ["main"] + [lab for lab, _, _ in self._rq5_variants()]
        rows.sort(key=lambda r: order.index(r["variant"]) if r["variant"] in order else len(order))
        pd.DataFrame(rows).to_csv(csv, index=False)
        return rows

    def clear_rq5_fits(self, labels):
        """Move the stored fits of the given rq5 variants aside, so that they are refitted."""
        aside = self.out / "fits" / "replaced"
        aside.mkdir(exist_ok=True)
        for lab in labels:
            for p in (self.out / "fits").glob("rq5_" + lab.replace("=", "_") + ".*npz"):
                p.rename(aside / f"{p.stem}.{int(time.time())}.npz")

    @staticmethod
    def _rq5_variants():
        """(label, arguments of vagueness.compute, transform) for every sensitivity variant."""
        variants = [(f"epsilon={e}", dict(eps=e), "identity") for e in C.EPSILON_GRID if e != C.EPSILON]
        variants += [(f"membership={k}", dict(kind=k), "identity") for k in ("linear", "gaussian")]
        variants += [("weights=bounded", dict(weight_set="bounded"), "identity"),
                     ("colour_balance=u_only", dict(dimensions=C.DIMENSIONS_TEMPERATURE_U), "identity")]
        variants += [(f"drop={d}", dict(drop=d), "identity") for d in C.DIMENSIONS]
        variants += [("link=sqrt", {}, "sqrt")]
        return variants

    @staticmethod
    def _eta_row(f, null, D, with_se):
        t = M.lr_test(f, null if not isinstance(null, float) else _LoglikOnly(null))
        row = {"eta": t["estimate"], "LR": t["LR"], "p_one_sided": t["p_one_sided"]}
        if with_se:
            se = M.profile_se(f, D, "eta")
            row.update({"se": se["se"], "ci_low": se["ci"][0], "ci_high": se["ci"][1]})
        return row


class _LoglikOnly:
    """Stand-in for a null fit when only its log-likelihood is needed."""

    def __init__(self, loglik):
        self.loglik = loglik


def _rq5_variant(task, analysis=None, base=None):
    """One sensitivity variant: recompute the index, refit the proposed model (with g), test eta."""
    label, kw, transform, (group, n_scenes, min_votes, n_nodes, out, with_se, null_loglik) = task
    if analysis is None:                     # worker process: rebuild the data
        analysis = Analysis(group, n_scenes, verbose=False, min_votes=min_votes, n_nodes=n_nodes,
                            quiet_setup=True)
    if base is None:
        base = M.load_fit(M.PROPOSED, analysis.D, Path(out) / "fits" / "proposed.npz")
    table = V.compute(analysis.ds, **kw)
    Dv = M.model_data(V.attach(analysis.ds, table, transform), analysis.log_gamma)
    tag = "rq5_" + label.replace("=", "_")
    f = analysis.get_fit(M.PROPOSED, base=base, D=Dv, tag=tag)
    seconds = f.seconds
    if f.loglik < null_loglik - 1e-6:
        # eta = 0 is a special case, so the fit stopped short of its optimum: the null fit
        # of the main analysis is also the null here (it does not depend on v), refit from it
        analysis._log(f"{tag}: below the null; refitting from the null")
        null_fit = M.load_fit(M.PROPOSED_NULL, Dv, Path(out) / "fits" / "proposed_eta0.npz")
        f = analysis.get_fit(M.PROPOSED, base=null_fit, D=Dv, tag=tag, refit=True)
        seconds += f.seconds
    t = M.lr_test(f, _LoglikOnly(null_loglik))
    row = {"variant": label, "share_vague": float((table.v > 0).mean()),
           "eta": t["estimate"], "LR": t["LR"], "p_one_sided": t["p_one_sided"],
           "loglik": f.loglik, "null_loglik": null_loglik}
    if with_se:
        for attempt in range(2):
            se, pfits = M.profile_se(f, Dv, "eta", return_fits=True)
            if se["at_optimum"] or attempt == 1:
                break
            best = max(pfits, key=lambda x: x.loglik)    # a profile point beats the fit: refit from it
            analysis._log(f"{tag}: profile point above the fit; refitting from it")
            f = analysis.get_fit(M.PROPOSED, base=best, D=Dv, tag=tag, refit=True)
            seconds += f.seconds
            t = M.lr_test(f, _LoglikOnly(null_loglik))
            row.update({"eta": t["estimate"], "LR": t["LR"], "p_one_sided": t["p_one_sided"],
                        "loglik": f.loglik})
        row.update({"se": se["se"], "ci_low": se["ci"][0], "ci_high": se["ci"][1],
                    "at_optimum": se["at_optimum"]})
    return row, seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default=C.GROUP_MAIN, choices=[C.GROUP_MAIN, C.GROUP_LOW_ACCURACY])
    ap.add_argument("--steps", default="all", help="comma-separated: index,refine,rq1,rq1d,rq2,rq2c,rq4,rq5 or all")
    ap.add_argument("--scenes", type=int, default=None, help="random subsample of scenes (quick runs)")
    ap.add_argument("--min-votes", type=int, default=0,
                    help="keep judges with at least this many votes (quick test runs only)")
    ap.add_argument("--folds", type=int, default=C.N_FOLDS, help="cross-validation folds of judges")
    ap.add_argument("--nodes", type=int, default=C.N_NODES, help="adaptive Gauss–Hermite nodes per judge")
    ap.add_argument("--se", action="store_true", help="profile standard errors (extra fits)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel processes for cross-validation and sensitivity fits (about 3 GB each)")
    ap.add_argument("--variants", default=None,
                    help="rq5 only: comma-separated variant labels to (re)compute, e.g. drop=colour_balance")
    ap.add_argument("--refit", action="store_true",
                    help="with --variants: refit those variants from the main proposed fit, ignoring stored fits")
    ap.add_argument("--refine", action="store_true",
                    help="cross-refit nested pairs until both are at their optima (slower, needed for the tests)")
    ap.add_argument("--with-proposed", action="store_true",
                    help="rq2c only: cross-validate the proposed model again with the competitors (slow)")
    ap.add_argument("--quiet", action="store_true", help="do not print the progress of each fit")
    a = ap.parse_args()
    steps = ["index", "rq1", "rq1d", "rq2", "rq2c", "rq4", "rq5"] if a.steps == "all" else a.steps.split(",")
    an = Analysis(a.group, a.scenes, not a.quiet, a.min_votes, a.nodes, a.folds, a.jobs, refine=a.refine)
    for s in steps:
        t = time.time()
        only = ([lab for lab, _, _ in Analysis._rq5_variants()] if a.variants == "all"
                else a.variants.split(",") if a.variants else None)
        if s == "rq5" and only and a.refit:
            an.clear_rq5_fits(only)
        res = (an.rq1(a.se) if s == "rq1" else an.rq1d(a.se) if s == "rq1d" else an.refine_step() if s == "refine"
               else an.rq5(a.se, a.jobs, only) if s == "rq5"
               else an.rq2c(a.with_proposed) if s == "rq2c" else getattr(an, s)())
        an.record(f"step:{s}", time.time() - t)
        an._log(f"step {s} done in {time.time() - t:.0f} s")
        if s in ("index", "rq1", "rq1d", "rq2c", "rq4", "refine"):
            print(json.dumps(res, indent=2, default=float)[:3000])


if __name__ == "__main__":
    main()

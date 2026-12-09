r"""Paired comparison model with ties, vagueness-dependent tie propensity and
judge-level sharpness.

Model (sequential form)
-----------------------
Let theta_i be the strength of item i and d = theta_i - theta_j. When item i is shown
on the left and item j on the right to judge r, the judge first decides whether to tie,

    P(i ~ j) = nu_ij / (nu_ij + gamma * exp(d / 2) + exp(-d / 2)),

and, if not, the direction,

    P_r(i > j | no tie) = expit(log gamma + beta_r * d),

with

    log nu_ij = log nu_0 + eta * v_ij + g(d)  [+ delta * dominated_ij]  [+ zeta * p0_ij],
    log beta_r ~ N(0, tau^2).

Here gamma is the order effect, nu_0 the baseline tie propensity, eta the effect of the
vagueness index v_ij, g the dependence of the tie propensity on the strength
difference (strength-dependent ties, in the spirit of Glickman, 2025), beta_r the
sharpness of judge r and tau its dispersion. The tie stage is free of beta_r, so the
two causes act on separate parts of the answer: the tie propensity on whether the
judge ties, the sharpness on how consistently the judge orders the items. With
beta_r = 1 for every judge the probabilities are those of the Davidson–Beaver model
with tie propensity nu_ij; with eta = 0 and g = 0 they are exactly Davidson–Beaver.
The proposed model includes g; the restricted model fixes g = 0.

The form matters. In the multiplicative form (``form="multiplicative"``), beta_r
multiplies the strengths in all three Davidson terms,

    P_r(i > j) ∝ gamma * exp(beta_r d / 2),  P_r(j > i) ∝ exp(-beta_r d / 2),  P_r(i ~ j) ∝ nu_ij,

so that ties also become unlikely at rate beta_r |d| / 2 as d grows. For a sharp judge
a tie is then plausible only at d ≈ 0, and every tie of such a judge creates a narrow,
deep valley of the likelihood at theta_i = theta_j: the surface has many local optima,
pairs of strengths can collapse to equal values to explain a few ties, and sharpness
acts on ties as well as on alternation. The sequential form removes beta_r from the
tie stage. The multiplicative form is kept for comparison and tests.

Optional terms (see ``Spec``): ``zeta`` multiplies p0_ij, the share of precisifications
in which the two items are indistinguishable (equivalence on the dimensions), and is
used only as a diagnostic of the effect of vagueness; ``delta`` shifts the tie
propensity of dominated pairs
(penumbral test); ``g`` is an even function of the strength difference, built from
bounded smooth basis functions
b_k(d) = 1 - exp(-(d / s_k)^2), so that g(d) = sum_k c_k b_k(d) is zero at d = 0 and
tends to sum_k c_k as |d| grows; ``tie_level`` adds lambda * m_ij to log nu_ij, with
m_ij = (theta_i + theta_j) / 2 the mean strength of the pair (strength-dependent ties of
Glickman, 2025, whose tie weight is linear in the mean strength; strengths are centred
within each scene, so m_ij is the mean strength relative to the scene); ``mixture`` mixes the base model with a component in which, with
probability lambda_ij = 1 - exp(-kappa v_ij), the pair is undecidable and the judge
ties with probability psi or picks a side at random.

Competitor: Rao–Kupper (``form="rao_kupper"``). A threshold model: with a = log gamma + d
and margin h_ij > 0,

    P(i > j) = expit(a - h_ij),  P(j > i) = expit(-a - h_ij),  P(i ~ j) = 1 - P(i > j) - P(j > i),

so that the judge ties when the logistic difference of the two items falls within the
margin (Rao and Kupper, 1967; the draw margin of TrueSkill is the normal analogue). The
linear predictor of the other forms enters the log margin, log h_ij = log h_0 + eta * v_ij
[+ ...]: vagueness widens the margin of indistinguishability. This form has no judge
sharpness (tau = False).

Estimation
----------
Penalised maximum marginal likelihood. For each judge, the integral over
u_r = log(beta_r) ~ N(0, tau^2) is computed by adaptive Gauss–Hermite quadrature: nodes
are placed at the posterior mode of u_r and scaled by its curvature. Nodes live on the
u scale, so that tau enters only through the prior density and the approximation stays
accurate while tau changes. In the sequential form only the direction stage depends on
beta_r. The centres are updated at the start of every L-BFGS-B run and, in the first
run, at every accepted iterate; later runs keep them fixed, so that each run minimises a
fixed smooth function (see ``fit`` for the stopping rule). Gradients are analytic;
``tests/test_gradients.py`` checks them against finite differences, and
``tests/test_forms.py`` checks the curvature in u used to place the nodes.

Adding a constant to every strength of a scene leaves all probabilities unchanged, so
strengths are centred within each scene (sum-to-zero constraint) by reparametrisation:
the objective is evaluated at the centred strengths and the gradient is projected on
the constraint. Without this, every scene contributes a flat direction and L-BFGS-B
converges very slowly. Centred strengths also carry a light ridge penalty, which keeps
the estimator finite when Ford's condition fails.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import norm

from . import config as C


def _log_phi(z):
    return -0.5 * z * z - 0.5 * np.log(2 * np.pi)


@dataclass
class Spec:
    """Model specification. The global parameters depend on the options.

    Attributes
    ----------
    name : label used in the outputs.
    eta : include the vagueness effect on the tie propensity.
    tau : include judge-level sharpness beta_r (random effect).
    delta : include a shift of the tie propensity for dominated pairs.
    zeta : include the effect of p0_ij (equivalence on the dimensions) on the tie propensity.
    strength_degree : number K of basis functions in g(d) = sum_{k<=K} c_k b_k(d); 0 for g = 0.
    mixture : use the mixture alternative instead of the vagueness term eta.
    estimate_gamma : estimate the order effect (otherwise it is fixed in the data).
    tie_level : add lambda * m_ij, m_ij the mean strength of the pair, to the tie
           linear predictor (strength-dependent ties of Glickman, 2025).
    form : "sequential" (main: tie decided first, free of beta_r; then the direction),
           "multiplicative" (beta_r multiplies the strengths in all three terms) or
           "rao_kupper" (threshold model for ties; requires tau = False and no mixture).
    fixed : parameters held at given values, e.g. {"eta": 0.0} for the null model.
    """
    name: str
    eta: bool = True
    tau: bool = True
    delta: bool = False
    zeta: bool = False
    strength_degree: int = 0
    mixture: bool = False
    estimate_gamma: bool = False
    tie_level: bool = False
    form: str = "sequential"
    fixed: dict = field(default_factory=dict)

    def global_names(self) -> list:
        names = ["log_gamma"] if self.estimate_gamma else []
        names.append("log_margin" if self.form == "rao_kupper" else "log_nu0")
        if self.eta and not self.mixture:
            names.append("eta")
        if self.delta:
            names.append("delta")
        if self.zeta:
            names.append("zeta")
        names += [f"c{k}" for k in range(1, self.strength_degree + 1)]
        if self.tie_level:
            names.append("tie_level")
        if self.mixture:
            names += ["log_kappa", "logit_psi"]
        if self.tau:
            names.append("log_tau")
        return names

    def replace(self, **kwargs) -> "Spec":
        d = dict(self.__dict__)
        d["fixed"] = dict(self.fixed)
        d.update(kwargs)
        return Spec(**d)


DAVIDSON_BEAVER = Spec("davidson_beaver", eta=False, tau=False)
PROPOSED = Spec("proposed", strength_degree=C.STRENGTH_DEGREE)          # main model
PROPOSED_NULL = Spec("proposed_eta0", strength_degree=C.STRENGTH_DEGREE, fixed={"eta": 0.0})
RESTRICTED = Spec("restricted")                                          # g = 0
RESTRICTED_NULL = Spec("restricted_eta0", fixed={"eta": 0.0})
PENUMBRAL = Spec("penumbral", delta=True, strength_degree=C.STRENGTH_DEGREE)
EQUIVALENCE = Spec("equivalence", zeta=True, strength_degree=C.STRENGTH_DEGREE)    # RQ1 diagnostic
EQUIVALENCE_NULL = Spec("equivalence_eta0", zeta=True, strength_degree=C.STRENGTH_DEGREE,
                        fixed={"eta": 0.0})
MIXTURE = Spec("mixture", mixture=True)

# Competitors for the prediction of unseen judges (RQ2): three tie mechanisms, each without
# and with the vagueness term, all without judge sharpness. The order effect is the one
# fixed in the data (P11), so the strength-dependent order effect of Glickman (2025) is
# not included: each real pair appears in a single orientation and it is not identified.
DAVIDSON_BEAVER_V = Spec("davidson_beaver_v", tau=False)
GLICKMAN = Spec("glickman", eta=False, tau=False, tie_level=True)
GLICKMAN_V = Spec("glickman_v", tau=False, tie_level=True)
RAO_KUPPER = Spec("rao_kupper", eta=False, tau=False, form="rao_kupper")
RAO_KUPPER_V = Spec("rao_kupper_v", tau=False, form="rao_kupper")
COMPETITORS = [DAVIDSON_BEAVER, DAVIDSON_BEAVER_V, GLICKMAN, GLICKMAN_V, RAO_KUPPER, RAO_KUPPER_V]


def model_data(dataset: dict, log_gamma) -> dict:
    """Arrays used by the model, from data.build followed by vagueness.attach.

    log_gamma : fixed log order effect, or None if the Spec estimates it.
    """
    return {"left": dataset["left"], "right": dataset["right"], "y": dataset["y"],
            "judge": dataset["judge"], "v": dataset["v"], "dom": dataset["dom"],
            "p0": dataset.get("p0", np.zeros(len(dataset["y"]))),
            "n_items": dataset["n_items"], "n_judges": int(dataset["judge"].max()) + 1,
            "item_group": np.arange(dataset["n_items"]) // len(C.VERSIONS),   # scene of each item
            "log_gamma": log_gamma}


def subset(D: dict, mask: np.ndarray) -> dict:
    """Selected votes, with judges re-indexed; item indices (and strengths) are kept."""
    out = {"n_items": D["n_items"], "log_gamma": D["log_gamma"]}
    if "item_group" in D:
        out["item_group"] = D["item_group"]
    for k in ("left", "right", "y", "v", "dom", "p0"):
        if k in D:
            out[k] = D[k][mask]
    out["original_judge"], out["judge"] = np.unique(D["judge"][mask], return_inverse=True)
    out["n_judges"] = len(out["original_judge"])
    return out


class Model:
    """Objective, gradient, quadrature centres and predictive probabilities."""

    def __init__(self, spec: Spec, D: dict, n_nodes: int = C.N_NODES, block: int = 300_000):
        if spec.form == "rao_kupper" and (spec.tau or spec.mixture):
            raise ValueError("the Rao–Kupper form has no judge sharpness and no mixture")
        self.spec, self.D = spec, D
        self.names = spec.global_names()
        self.n, self.J = D["n_items"], D["n_judges"]
        x, w = np.polynomial.hermite_e.hermegauss(n_nodes)    # nodes for N(0, 1)
        self.x, self.log_w = x, np.log(w / np.sqrt(2 * np.pi))
        self.centre, self.scale = np.zeros(self.J), np.full(self.J, C.TAU_START)
        N = len(D["y"])
        self.blocks = [np.arange(a, min(a + block, N)) for a in range(0, N, block)]
        group = D.get("item_group")
        self.group = np.zeros(self.n, dtype=np.int64) if group is None else np.asarray(group)
        self.group_size = np.bincount(self.group).astype(float)

    # ------------------------------------------------------------ parameters
    def centre_items(self, x):
        """Subtract the mean within each scene (projection on the sum-to-zero constraint)."""
        mean = np.bincount(self.group, x, len(self.group_size)) / self.group_size
        return x - mean[self.group]

    def split(self, par):
        """(centred strengths, dict of global parameters)."""
        return self.centre_items(par[:self.n]), dict(zip(self.names, par[self.n:]))

    def penalty(self, par) -> float:
        theta = self.centre_items(par[:self.n])
        return C.RIDGE * float(theta @ theta)

    # ------------------------------------------------------ per-vote terms
    def _terms(self, theta, g, idx, beta, what="all"):
        """Log-probability of each observed answer and its derivatives.

        Both forms depend on the strengths only through d = theta_left - theta_right.
        what = "probs" returns (P_left, P_right, P_tie); "ell" returns the
        log-probabilities; "all" returns (ell, d ell/d theta_left, d ell/d theta_right,
        dict of d ell/d global, d ell/d beta); "curv" returns (d ell/d beta,
        d2 ell/d beta2), the latter only for the forms without mixture.
        """
        D, s = self.D, self.spec
        left, right, y, v = D["left"][idx], D["right"][idx], D["y"][idx], D["v"][idx]
        d = theta[left] - theta[right]
        lg = g["log_gamma"] if "log_gamma" in g else D["log_gamma"]
        base_name = "log_margin" if s.form == "rao_kupper" else "log_nu0"
        a_tie = np.full(len(idx), g[base_name])                # log nu_ij (log h_ij for Rao–Kupper)
        if "eta" in g:
            a_tie = a_tie + g["eta"] * v
        if "delta" in g:
            a_tie = a_tie + g["delta"] * D["dom"][idx]
        if "zeta" in g:
            a_tie = a_tie + g["zeta"] * D["p0"][idx]
        g_prime = np.zeros(len(idx))                       # d g / d d
        basis = []
        for k in range(1, s.strength_degree + 1):
            c, sk = g[f"c{k}"], C.STRENGTH_SCALES[k - 1]
            e = np.exp(-(d / sk) ** 2)
            basis.append(1.0 - e)
            a_tie = a_tie + c * basis[-1]
            g_prime = g_prime + c * 2 * d / sk ** 2 * e
        if "tie_level" in g:
            level = 0.5 * (theta[left] + theta[right])        # mean strength of the pair
            a_tie = a_tie + g["tie_level"] * level
        is_l, is_r, is_t = (y == 0), (y == 1), (y == 2)

        if s.form == "rao_kupper":
            h = np.exp(a_tie)
            x = lg + d
            # log P(tie) = -x + log(2 sinh h) - log(1 + e^{h - x}) - log(1 + e^{-h - x})
            sp_a, sp_b = np.logaddexp(0.0, h - x), np.logaddexp(0.0, -h - x)
            log_t = -x + h + np.log(-np.expm1(-2 * h)) - sp_a - sp_b
            log_l, log_r = -np.logaddexp(0.0, h - x), -np.logaddexp(0.0, h + x)
            if what == "probs":
                return np.exp(log_l), np.exp(log_r), np.exp(log_t)
            logp = np.choose(y, [log_l, log_r, log_t])
            s_hx, s_hpx, s_mhx = expit(h - x), expit(h + x), expit(-h - x)
            dx = np.choose(y, [s_hx, -s_hpx, -1 + s_hx + s_mhx])
            dh = np.choose(y, [-s_hx, -s_hpx, 1 + 2 * np.exp(-2 * h) / -np.expm1(-2 * h) - s_hx + s_mhx])
            dd = dx + dh * h * g_prime
            dlg = dx
            da = dh * h                                       # d ell / d log h_ij
            dbeta = np.zeros(len(idx))
            d2beta = np.zeros(len(idx))
        elif s.form == "sequential":
            # stage 1, tie or not, free of beta: Davidson–Beaver with beta = 1
            t_l, t_r = lg + 0.5 * d, -0.5 * d
            m = np.maximum(np.maximum(t_l, t_r), a_tie)
            e_l, e_r, e_t = np.exp(t_l - m), np.exp(t_r - m), np.exp(a_tie - m)
            z = e_l + e_r + e_t
            q_l, q_r, q_t = e_l / z, e_r / z, e_t / z
            n_ = q_l + q_r                                  # P(no tie)
            # stage 2, direction given no tie: logistic in log gamma + beta d
            x = lg + beta * d
            sig = expit(x)
            p_l, p_r, p_t = n_ * sig, n_ * (1 - sig), q_t
        elif s.form == "multiplicative":
            # Davidson–Beaver with all strengths multiplied by beta (shifted by the mean
            # strength of the pair, which cancels in the softmax)
            t_l, t_r = lg + 0.5 * beta * d, -0.5 * beta * d
            m = np.maximum(np.maximum(t_l, t_r), a_tie)
            e_l, e_r, e_t = np.exp(t_l - m), np.exp(t_r - m), np.exp(a_tie - m)
            z = e_l + e_r + e_t
            p_l, p_r, p_t = e_l / z, e_r / z, e_t / z
        else:
            raise ValueError(s.form)

        if s.mixture:
            kappa, psi = np.exp(g["log_kappa"]), expit(g["logit_psi"])
            lam = -np.expm1(-kappa * v)
        if what == "probs":
            if s.mixture:
                half = lam * (1 - psi) / 2
                return (1 - lam) * p_l + half, (1 - lam) * p_r + half, (1 - lam) * p_t + lam * psi
            return p_l, p_r, p_t

        # log-probability of the observed answer and its derivatives with respect to
        # d, log gamma, log nu_ij (a) and beta, for the base (non-mixture) form
        if s.form == "rao_kupper":
            pass                                             # computed above
        elif s.form == "sequential":
            nontie = ~is_t
            log_z = m + np.log(z)                                   # stable log-softmax
            log_dir = np.where(is_l, -np.logaddexp(0.0, -x), -np.logaddexp(0.0, x))
            logp = np.where(is_t, a_tie - log_z, np.logaddexp(t_l, t_r) - log_z + log_dir)
            share_l = expit(t_l - t_r)                              # q_l / (q_l + q_r), stable
            r1_l = np.where(is_t, -q_l, share_l - q_l)
            r1_r = np.where(is_t, -q_r, (1 - share_l) - q_r)
            r1_t = np.where(is_t, 1 - q_t, -q_t)
            r2 = np.where(nontie, is_l - sig, 0.0)
            dd = 0.5 * (r1_l - r1_r) + r1_t * g_prime + r2 * beta
            dlg = r1_l + r2
            da = r1_t
            dbeta = r2 * d
            d2beta = -np.where(nontie, sig * (1 - sig), 0.0) * d ** 2
        else:
            logp = np.choose(y, [t_l, t_r, a_tie]) - m - np.log(z)
            r_l, r_r, r_t = is_l - p_l, is_r - p_r, is_t - p_t
            dd = 0.5 * beta * (r_l - r_r) + r_t * g_prime
            dlg = r_l
            da = r_t
            dbeta = 0.5 * d * (r_l - r_r)
            # t is linear in beta with coefficients (d/2, -d/2, 0): minus their variance
            c_mean = 0.5 * d * (p_l - p_r)
            d2beta = -((p_l + p_r) * 0.25 * d ** 2 - c_mean ** 2)

        if s.mixture:
            p_db = np.exp(logp)
            q = np.where(is_t, psi, (1 - psi) / 2)
            p_mix = (1 - lam) * p_db + lam * q
            ell = np.log(p_mix)
            w = (1 - lam) * p_db / p_mix          # weight of the base component
        else:
            ell, w = logp, 1.0
        if what == "ell":
            return ell
        if what == "curv":
            return w * dbeta, (None if s.mixture else d2beta)
        # the mean-strength term moves both strengths in the same direction
        lvl = da * g["tie_level"] / 2 if "tie_level" in g else 0.0
        grad_tl = w * (dd + lvl)
        grad_tr = w * (-dd + lvl)
        grad = {}
        if "log_gamma" in g:
            grad["log_gamma"] = w * dlg
        grad[base_name] = w * da
        if "eta" in g:
            grad["eta"] = w * da * v
        if "delta" in g:
            grad["delta"] = w * da * D["dom"][idx]
        if "zeta" in g:
            grad["zeta"] = w * da * D["p0"][idx]
        for k in range(1, s.strength_degree + 1):
            grad[f"c{k}"] = w * da * basis[k - 1]
        if "tie_level" in g:
            grad["tie_level"] = w * da * level
        if s.mixture:
            grad["log_kappa"] = (q - p_db) * kappa * v * np.exp(-kappa * v) / p_mix
            grad["logit_psi"] = lam * psi * (1 - psi) * np.where(is_t, 1.0, -0.5) / p_mix
        return ell, grad_tl, grad_tr, grad, w * dbeta

    def _accumulate(self, G, idx, grad_tl, grad_tr, grad, weight=None):
        D = self.D
        if weight is not None:
            grad_tl, grad_tr = grad_tl * weight, grad_tr * weight
        G[:self.n] += np.bincount(D["left"][idx], grad_tl, self.n) + np.bincount(D["right"][idx], grad_tr, self.n)
        for k, name in enumerate(self.names):
            if name in grad:
                G[self.n + k] += (grad[name] * weight).sum() if weight is not None else grad[name].sum()

    # ------------------------------------------ marginal log-likelihood
    def _nodes(self):
        """Quadrature nodes u = log(beta) for each judge, shape (J, Q)."""
        return self.centre[:, None] + self.scale[:, None] * self.x[None, :]

    def _log_prior(self, U, tau):
        return -0.5 * (U / tau) ** 2 - np.log(tau) - 0.5 * np.log(2 * np.pi)

    def _pass(self, par, with_terms: bool):
        """One pass over the votes at every node: per-judge log-likelihoods L (J, Q)
        and, if requested, the per-vote derivative terms at each node."""
        theta, g = self.split(par)
        judge = self.D["judge"]
        U = self._nodes()
        L = np.zeros_like(U)
        stored = []
        for idx in self.blocks:
            j = judge[idx]
            per_q = []
            for q in range(len(self.x)):
                beta = np.exp(np.minimum(U[j, q], 50.0))
                if with_terms:
                    ell, gl, gr, grad, _ = self._terms(theta, g, idx, beta)
                    per_q.append((gl, gr, grad))
                else:
                    ell = self._terms(theta, g, idx, beta, "ell")
                L[:, q] += np.bincount(j, ell, self.J)
            stored.append(per_q)
        return L, stored

    def _posterior(self, L, tau):
        """Per-judge marginal log-likelihood and posterior weights of the nodes."""
        U = self._nodes()
        A = (L + self.log_w[None, :] + self._log_prior(U, tau) - _log_phi(self.x)[None, :]
             + np.log(self.scale)[:, None])
        ll = logsumexp(A, axis=1)
        return ll, np.exp(A - ll[:, None])

    def judge_loglik(self, par):
        """Marginal log-likelihood of each judge (no penalty) and node posteriors."""
        theta, g = self.split(par)
        if not self.spec.tau:
            judge, out = self.D["judge"], np.zeros(self.J)
            for idx in self.blocks:
                out += np.bincount(judge[idx], self._terms(theta, g, idx, 1.0, "ell"), self.J)
            return out, None
        L, _ = self._pass(par, with_terms=False)
        return self._posterior(L, np.exp(g["log_tau"]))

    def objective(self, par):
        """Negative penalised log-likelihood and its gradient."""
        theta, g = self.split(par)
        G = np.zeros_like(par)
        if not self.spec.tau:
            ll = 0.0
            for idx in self.blocks:
                ell, gl, gr, grad, _ = self._terms(theta, g, idx, 1.0)
                ll += ell.sum()
                self._accumulate(G, idx, gl, gr, grad)
        else:
            tau = np.exp(g["log_tau"])
            L, stored = self._pass(par, with_terms=True)
            lj, post = self._posterior(L, tau)
            ll = lj.sum()
            judge = self.D["judge"]
            for idx, per_q in zip(self.blocks, stored):
                j = judge[idx]
                for q, (gl, gr, grad) in enumerate(per_q):
                    self._accumulate(G, idx, gl, gr, grad, post[j, q])
            U = self._nodes()
            # d log N(u; 0, tau^2) / d log tau = -1 + u^2 / tau^2
            G[self.n + self.names.index("log_tau")] += np.sum(post * (-1.0 + (U / tau) ** 2))
        f = -ll + self.penalty(par)
        grad = -G
        grad[:self.n] = self.centre_items(grad[:self.n] + 2 * C.RIDGE * theta)
        return f, grad

    # ------------------------------------------------- quadrature centres
    def _score_curvature_u(self, theta, g, u, h=1e-3):
        """Per-judge first and second derivatives of sum(ell) with respect to u = log(beta).

        With b = beta: d ell/du = b * d ell/db and d2 ell/du2 = b * d ell/db + b^2 *
        d2 ell/db2, with d2 ell/db2 analytic for both forms (``_terms`` with "curv"). For
        the mixture the second derivative is obtained by central differences.
        """
        judge = self.D["judge"]
        S, H = np.zeros(self.J), np.zeros(self.J)
        for idx in self.blocks:
            j = judge[idx]
            beta = np.exp(np.minimum(u[j], 50.0))
            gb, hb = self._terms(theta, g, idx, beta, "curv")
            S += np.bincount(j, gb * beta, self.J)
            if hb is not None:
                H += np.bincount(j, gb * beta + beta ** 2 * hb, self.J)
        if self.spec.mixture:
            H = (self._score_only(theta, g, u + h) - self._score_only(theta, g, u - h)) / (2 * h)
        return S, H

    def _score_only(self, theta, g, u):
        judge = self.D["judge"]
        S = np.zeros(self.J)
        for idx in self.blocks:
            beta = np.exp(u[judge[idx]])
            S += np.bincount(judge[idx], self._terms(theta, g, idx, beta, "curv")[0] * beta, self.J)
        return S

    def update_centres(self, par, iterations: int = 5):
        """Posterior mode and curvature of u_r = log(beta_r) for each judge (Newton steps
        from the current centres)."""
        if not self.spec.tau:
            return
        theta, g = self.split(par)
        inv_tau2 = np.exp(-2 * g["log_tau"])
        u = self.centre.copy()
        for _ in range(iterations):
            S, H = self._score_curvature_u(theta, g, u)
            S, H = S - u * inv_tau2, np.minimum(H - inv_tau2, -1e-6)   # add the N(0, tau^2) prior
            u = np.clip(np.nan_to_num(u + np.clip(-S / H, -1.0, 1.0)), -12.0, 12.0)
        H = np.nan_to_num(self._score_curvature_u(theta, g, u)[1], nan=-1.0) - inv_tau2
        # the posterior of u_r should not be much wider than its prior: cap the scale at
        # 2 tau (a flat or convex region at a poor trial point would otherwise spread
        # the nodes far enough for exp(u) to overflow)
        tau = np.exp(g["log_tau"])
        self.centre = u
        self.scale = np.clip(1.0 / np.sqrt(np.maximum(-H, 1e-12)), 1e-3, 2.0 * tau)

    # ----------------------------------------------- predictive probabilities
    def marginal_probs(self, par, n_nodes: int = 21):
        """(P_left, P_right, P_tie) per vote for a new judge, integrating beta over its prior."""
        theta, g = self.split(par)
        out = np.zeros((len(self.D["y"]), 3))
        if not self.spec.tau:
            for idx in self.blocks:
                out[idx] = np.column_stack(self._terms(theta, g, idx, 1.0, "probs"))
            return out
        x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
        w = w / w.sum()
        tau = np.exp(g["log_tau"])
        for idx in self.blocks:
            for xq, wq in zip(x, w):
                out[idx] += wq * np.column_stack(self._terms(theta, g, idx, np.exp(tau * xq), "probs"))
        return out


@dataclass
class Fit:
    """Result of ``fit``. ``loglik`` excludes the ridge penalty; ``grad_max`` is the
    largest absolute gradient over the free parameters at the solution; ``seconds`` is
    the wall-clock time of the fit and ``evaluations`` the number of objective
    evaluations."""
    spec: Spec
    par: np.ndarray
    loglik: float
    success: bool
    iterations: int
    model: Model = field(repr=False)
    grad_max: float = float("nan")
    seconds: float = float("nan")
    evaluations: int = -1

    def globals(self) -> dict:
        return dict(zip(self.model.names, self.par[self.model.n:]))

    def theta(self) -> np.ndarray:
        """Strengths centred within each scene."""
        return self.model.centre_items(self.par[:self.model.n])

    def summary(self) -> dict:
        g = {k: float(v) for k, v in self.globals().items()}
        if "log_tau" in g:
            g["tau"] = float(np.exp(g["log_tau"]))
        if "log_nu0" in g:
            g["nu0"] = float(np.exp(g["log_nu0"]))
        if "log_margin" in g:
            g["margin"] = float(np.exp(g["log_margin"]))
        return {"model": self.spec.name, "loglik": float(self.loglik), "success": self.success,
                "iterations": self.iterations, "evaluations": int(self.evaluations),
                "seconds": float(self.seconds), "grad_max": float(self.grad_max),
                "n_votes": int(len(self.model.D["y"])),
                "n_judges": int(self.model.J), "parameters": g}


def _start(m: Model, base: Fit | None):
    g = {"log_gamma": 0.0, "eta": 0.0, "delta": 0.0, "zeta": 0.0, "log_kappa": np.log(0.5),
         "logit_psi": 0.0, "log_tau": np.log(C.TAU_START)}
    p_tie = max(float(np.mean(m.D["y"] == 2)), 1e-3)
    g["log_nu0"] = np.log(2 * p_tie / (1 - p_tie))   # Davidson tie rate at equal strengths
    g["log_margin"] = np.log(2 * np.arctanh(min(p_tie, 0.99)))   # Rao–Kupper: P(tie | d = 0) = tanh(h / 2)
    g["tie_level"] = 0.0
    g.update({f"c{k}": 0.0 for k in range(1, 5)})
    theta = np.zeros(m.n)
    if base is not None:                              # warm start from a previous fit
        theta = base.theta().copy()
        g.update(base.globals())
    g.update(m.spec.fixed)
    return np.concatenate([theta, [g[k] for k in m.names]])


# Box constraints on the global parameters. They are far from any plausible value and
# only keep the line search away from regions where the objective overflows.
GLOBAL_BOUNDS = {"log_gamma": (-3.0, 3.0), "log_nu0": (-15.0, 15.0), "eta": (-20.0, 20.0),
                 "delta": (-20.0, 20.0), "zeta": (-20.0, 20.0), "log_kappa": (-12.0, 5.0), "logit_psi": (-8.0, 8.0),
                 "log_tau": (float(np.log(1e-3)), float(np.log(5.0)))}
GLOBAL_BOUNDS.update({f"c{k}": (-20.0, 20.0) for k in range(1, 5)})
GLOBAL_BOUNDS.update({"log_margin": (-12.0, 4.0), "tie_level": (-20.0, 20.0)})


def fit(spec: Spec, D: dict, base: Fit | None = None, rounds: int = C.FIT_ROUNDS, maxiter: int = 1000,
        tol: float = C.FIT_TOL, n_nodes: int = C.N_NODES, verbose: bool = False,
        progress_every: int = 25, checkpoint=None) -> Fit:
    """Penalised maximum marginal likelihood.

    base : previous fit used as a warm start (strengths, shared globals and, when the
           judges coincide, the quadrature centres).
    rounds : maximum number of L-BFGS-B runs; after the first run (which may take
             ``maxiter`` iterations) each run is capped at config.FIT_MAXITER_LATER
             iterations, and the fit stops when a run improves the objective by less
             than tol, whether or not L-BFGS-B met its own criterion. Each run restarts the
             quasi-Newton memory, which helps on the flat directions of the strengths.
             Quadrature centres are updated fully at the start of each run. In the
             first run they also move by two Newton steps at each accepted iterate
             (every evaluation of a line search uses the same approximation); in later
             runs they are fixed, so that each run minimises a fixed smooth function.
    n_nodes : adaptive Gauss–Hermite nodes per judge.
    verbose : print the objective every ``progress_every`` evaluations and after each run.
    checkpoint : optional path; the current solution is saved there (``save_fit`` format)
             after each run, so that an interrupted fit can be resumed from it.
    """
    start_time = time.perf_counter()
    m = Model(spec, D, n_nodes=n_nodes)
    if base is not None and base.spec.tau and spec.tau and base.model.J == m.J:
        m.centre, m.scale = base.model.centre.copy(), base.model.scale.copy()
    par = _start(m, base)
    bounds = [(None, None)] * m.n
    for name in m.names:
        bounds.append((spec.fixed[name], spec.fixed[name]) if name in spec.fixed else GLOBAL_BOUNDS[name])
    f_prev, total_it, res = np.inf, 0, None
    n_eval = [0]

    def counted(x):
        n_eval[0] += 1
        f, g = m.objective(x)
        if not np.isfinite(f):                 # reject the trial point in the line search
            return 1e30, np.zeros_like(g)
        if verbose and n_eval[0] % progress_every == 0:
            print(f"  [{spec.name}] evaluation {n_eval[0]}: objective = {f:.4f}, "
                  f"elapsed = {time.perf_counter() - start_time:.0f} s", flush=True)
        return f, g

    def accepted(xk):
        # move the quadrature centres only at accepted iterates, so that every
        # evaluation within a line search uses the same approximation
        m.update_centres(xk, iterations=2)

    for r in range(rounds if spec.tau else 1):
        m.update_centres(par)
        # first run: centres follow the accepted iterates (fast progress from a poor
        # start); later runs: centres fixed within the run, so that L-BFGS-B minimises a
        # fixed smooth function and its stopping rule refers to that function
        res = minimize(counted, par, jac=True, method="L-BFGS-B", bounds=bounds,
                       callback=accepted if (spec.tau and r == 0) else None,
                       options={"maxiter": maxiter if r == 0 else min(maxiter, C.FIT_MAXITER_LATER),
                                "maxcor": C.FIT_MAXCOR, "ftol": C.FIT_FTOL,
                                "gtol": C.FIT_GTOL})
        par, total_it = res.x, total_it + res.nit
        if verbose:
            print(f"  [{spec.name}] round {r + 1}: objective = {res.fun:.4f}, "
                  f"iterations = {res.nit}, converged = {res.success}", flush=True)
        if checkpoint is not None:
            save_fit(Fit(spec, par, -(res.fun - m.penalty(par)), bool(res.success), total_it, m,
                         float("nan"), time.perf_counter() - start_time, n_eval[0]), checkpoint)
        if r > 0 and abs(f_prev - res.fun) < tol:   # a fixed-centre run no longer improves
            break
        f_prev = res.fun
    free = np.array([lo is None or lo != hi for lo, hi in bounds])
    grad_max = float(np.abs(res.jac[free]).max())
    return Fit(spec, par, -(res.fun - m.penalty(par)), bool(res.success), total_it, m, grad_max,
               time.perf_counter() - start_time, n_eval[0])


def quadrature_check(fit_: Fit, n_nodes: int = 21) -> dict:
    """Log-likelihood of a fit recomputed with more quadrature nodes.

    The accuracy of adaptive Gauss–Hermite quadrature decreases as tau grows (the
    posterior of log beta_r becomes skewed); a small difference indicates that the
    number of nodes used in the fit is sufficient.
    """
    if not fit_.spec.tau:
        return {"n_nodes": n_nodes, "loglik": fit_.loglik, "difference": 0.0}
    m = Model(fit_.spec, fit_.model.D, n_nodes=n_nodes)
    m.centre, m.scale = fit_.model.centre, fit_.model.scale
    m.update_centres(fit_.par)
    ll = float(m.judge_loglik(fit_.par)[0].sum())
    return {"n_nodes": n_nodes, "loglik": ll, "difference": ll - fit_.loglik}


def lr_test(fit_alt: Fit, fit_null: Fit, name: str = "eta") -> dict:
    """One-sided likelihood ratio test of H0: name = 0 against H1: name > 0 (signed root)."""
    lr = max(2 * (fit_alt.loglik - fit_null.loglik), 0.0)
    est = fit_alt.globals()[name]
    return {"parameter": name, "estimate": float(est), "LR": float(lr),
            "p_one_sided": float(norm.sf(np.sign(est) * np.sqrt(lr)))}


def profile_se(fit_: Fit, D: dict, name: str, h: float = 0.05, level: float = 1 - C.ALPHA,
               return_fits: bool = False):
    """Standard error of a global parameter from the curvature of its profile likelihood.

    Refits the model with the parameter held at estimate +/- h (warm start) and uses the
    second difference of the profile log-likelihood. Returns a Wald-type interval.

    If a profile fit reaches a higher log-likelihood than ``fit_``, then ``fit_`` stopped
    short of its optimum: the curvature is not valid, the standard error is NaN and
    ``at_optimum`` is False. With ``return_fits`` the two profile fits are also returned,
    so that the caller can refit from the better one.
    """
    est = fit_.globals()[name]
    fits = []
    for sgn in (+1, -1):
        spec = fit_.spec.replace(fixed={**fit_.spec.fixed, name: est + sgn * h})
        fits.append(fit(spec, D, base=fit_, n_nodes=len(fit_.model.x)))
    ll = [f.loglik for f in fits]
    at_optimum = bool(max(ll) <= fit_.loglik + 1e-3)
    curv = (ll[0] + ll[1] - 2 * fit_.loglik) / h ** 2
    se = float(np.sqrt(-1 / curv)) if (curv < 0 and at_optimum) else float("nan")
    z = norm.ppf(0.5 + level / 2)
    res = {"parameter": name, "estimate": float(est), "se": se, "level": level,
           "ci": [float(est - z * se), float(est + z * se)], "at_optimum": at_optimum,
           "profile_loglik": [float(x) for x in ll]}
    return (res, fits) if return_fits else res


def save_fit(fit_: Fit, path) -> None:
    """Store parameters, log-likelihood and quadrature centres of a fit (.npz)."""
    np.savez(path, par=fit_.par, loglik=fit_.loglik, success=fit_.success,
             iterations=fit_.iterations, centre=fit_.model.centre, scale=fit_.model.scale,
             names=np.array(fit_.model.names), grad_max=fit_.grad_max, seconds=fit_.seconds,
             evaluations=fit_.evaluations, n_nodes=len(fit_.model.x), form=fit_.spec.form)


def load_fit(spec: Spec, D: dict, path) -> Fit:
    """Rebuild a Fit saved by ``save_fit`` for the same spec and data."""
    z = np.load(path, allow_pickle=False)
    m = Model(spec, D, n_nodes=int(z["n_nodes"]) if "n_nodes" in z else C.N_NODES)
    if list(z["names"]) != m.names or len(z["par"]) != m.n + len(m.names):
        raise ValueError(f"{path} does not match spec {spec.name}")
    form = str(z["form"]) if "form" in z else "multiplicative"     # files saved before the option
    if form != spec.form:
        raise ValueError(f"{path} was fitted with the {form} form, not the {spec.form} form")
    if len(z["centre"]) == m.J:
        m.centre, m.scale = z["centre"], z["scale"]
    extra = {k: (int(z[k]) if k == "evaluations" else float(z[k]))
             for k in ("grad_max", "seconds", "evaluations") if k in z}
    return Fit(spec, z["par"], float(z["loglik"]), bool(z["success"]), int(z["iterations"]), m, **extra)

# vague-pc

Paired comparison models with ties in which the tie propensity of a pair depends on the
vagueness of the comparative predicate, and not only on the closeness of the strengths
of the items.

This repository contains the code and the analysis protocol of the paper
*Vagueza explícita em comparações pareadas* (citation to be added). It implements:

* a **pairwise vagueness index** computed from measured attributes of the items,
  independently of the observed judgments;
* an **extension of the Davidson–Beaver model** in which the tie propensity depends on
  the index and on the strength difference, and the sharpness of the preference depends
  on the judge;
* the **estimation** (penalised maximum marginal likelihood with adaptive
  Gauss–Hermite quadrature), the **tests** and the **evaluation by judge**;
* the **empirical analysis** of the REPID dataset and a **simulation study**.

The package is meant to be used in other applications too: the public interface
(`vagueness_index` and `VaguePC`) does not depend on the REPID data, and the code is
released under the MIT license, so anyone may use, modify and redistribute it for any
purpose.

## Using the model with your own data

Install from GitHub (Python 3.10 or later):

```bash
pip install git+https://github.com/engsisdaniel/vague-pc
```

You need, for each judgment, the two items (the one shown first and the other one), the
answer (`"left"`, `"right"` or `"tie"`) and, ideally, the judge; and, for each item, its
suitability on the dimensions of the question asked to the judges, measured from a
source independent of the judgments (attributes, expert ratings, a separate rating
task). Higher suitability means the item satisfies the dimension better.

```python
import numpy as np
import pandas as pd
from vaguepc import VaguePC, vagueness_index

# items: one row per item, one column per dimension (suitability scores)
items = pd.DataFrame({"comfort": [...], "price": [...], "design": [...]},
                     index=["A", "B", "C", ...])
# judgments: one row per answer
judgments = pd.DataFrame({"left": [...], "right": [...], "outcome": [...], "judge": [...]})

# 1. vagueness index of every compared pair
pos = {item: k for k, item in enumerate(items.index)}
pairs = judgments[["left", "right"]].drop_duplicates()
index = vagueness_index(items.to_numpy(),
                        np.column_stack([pairs["left"].map(pos), pairs["right"].map(pos)]),
                        epsilon=0.02)
pairs = pairs.assign(v=index["v"].to_numpy())
judgments = judgments.merge(pairs, on=["left", "right"])

# 2. fit the model
model = VaguePC(order_effect="estimate")      # or order_effect=1.0 for no order effect
model.fit(judgments["left"], judgments["right"], judgments["outcome"],
          vagueness=judgments["v"], judge=judgments["judge"])
model.params_        # eta, nu0, gamma, c1, c2, tau
model.strengths_     # strength of each item

# 3. does vagueness change the propensity to tie? (two-sided likelihood-ratio test)
model.test_vagueness()   # eta, LR, p_value, se, 95% interval

# 4. probabilities of left, right and tie for a new judge
model.predict_proba(["A", "B"], ["C", "A"], vagueness=[0.4, 0.0])
```

Options: `VaguePC(vagueness_term=False)` drops $\eta\,v_{ij}$ from the tie propensity,
so the model needs no vagueness index (useful when no independent description of the
items exists; in the paper, the vagueness term separates a cause of ties but adds little
to the prediction of unseen judges, which comes mostly from $g$ and the judge sharpness);
`strength_term=False` drops the dependence of ties on the strength
difference; `judge_sharpness=False` fits without judge ids; `groups=` in `fit` handles
items compared only within groups (as the scenes of REPID). `vagueness_index` accepts
other membership functions (`membership="linear"` or `"gaussian"`), a restricted set of
weightings (`weight_set="bounded"`) and other tolerances. The interface is in
`vaguepc/api.py`; the lower-level functions used in the paper are in `vaguepc/model.py`
and `vaguepc/vagueness.py`. `tests/test_api.py` shows a complete run on simulated data.

## Model

Let $\theta_i$ be the strength of item $i$ and $d = \theta_i - \theta_j$. When item $i$
is shown on the left and item $j$ on the right to judge $r$, the judge first decides
whether to tie and, if not, the direction:

$$
P(i \sim j) = \frac{\nu_{ij}}{\nu_{ij} + \gamma\,e^{d/2} + e^{-d/2}},\qquad
P_r(i \succ j \mid \text{no tie}) = \frac{1}{1 + e^{-(\log\gamma + \beta_r d)}},
$$

with

$$
\log\nu_{ij} = \log\nu_0 + \eta\,v_{ij} + g(d),\qquad
g(d) = \sum_{k=1}^{2} c_k\bigl(1 - e^{-(d/s_k)^2}\bigr),\qquad
\log\beta_r \sim \mathcal{N}(0,\tau^2),
$$

and $s = (0.5, 1.5)$.
Here $\gamma$ is the order effect, $\nu_0$ the baseline tie propensity, $v_{ij}$ the
vagueness index of the pair, $\eta$ its effect, $g$ the dependence of the tie
propensity on the strength difference (strength-dependent ties, in the spirit of
Glickman, 2025; $g(0) = 0$), and $\beta_r$ the sharpness of judge $r$. The tie stage is
free of sharpness, and sharpness governs only how consistently the judge orders the
items. With $\beta_r = 1$ for every judge the probabilities are those of the
Davidson–Beaver model with tie propensity $\nu_{ij}$; with $\eta = 0$ and $g = 0$ they
are exactly Davidson–Beaver. The **restricted model** fixes $g = 0$.

The form matters. If $\beta_r$ multiplies the strengths in all three Davidson terms (the
multiplicative form, available as `form="multiplicative"`), ties also become unlikely at
rate $\beta_r\lvert d\rvert/2$, so every tie of a sharp judge creates a narrow, deep
valley of the likelihood at $\theta_i = \theta_j$; the likelihood then has many local
optima, and the sharpness acts on ties as well as on alternation.

**Vagueness index.** The predicate is decomposed into $F$ dimensions with memberships
$\mu_f(i)\in[0,1]$. A precisification is a weight vector $w$ in an admissible set $W$
(the simplex by default), and $d_{ij}(w) = \sum_f w_f(\mu_f(i)-\mu_f(j))$. With tolerance
$\varepsilon$, $P^{+}_{ij}$ and $P^{-}_{ij}$ are the fractions of $W$ in which
$d_{ij}(w) > \varepsilon$ and $d_{ij}(w) < -\varepsilon$, and
$v_{ij} = 2\min(P^{+}_{ij}, P^{-}_{ij})$. Dominated and equivalent pairs get $v_{ij} = 0$.

Variants used in the analysis: the restricted model ($g = 0$); a diagnostic model that
adds $\zeta\,P^{0}_{ij}$, the share of precisifications in which the items are
indistinguishable (equivalence on the dimensions); a penumbral model
that adds a shift $\delta$ for dominated pairs; and a mixture alternative in which, with
probability $\lambda_{ij} = 1 - e^{-\kappa v_{ij}}$, the pair is undecidable. See the
docstrings of `vaguepc/model.py` and `vaguepc/vagueness.py` for the details.

## Data

The empirical analysis uses the REPID annotations of the DEAR dataset (Plohotnuk et al.,
arXiv:2512.05209), Hugging Face dataset `vsevolodpl/REPID`, at the pinned revision
`62b05892a8b5344fa5fd2d321120a314b071ae97`. Each scene has six renderings of a photograph
(Photoshop "Auto" and five experts), and judges answered "which image is preferable?"
with *left*, *right* or *both equally preferable* (the tie). Control pairs show the same
image on both sides.

The data are not stored in this repository. `scripts/download_data.py` downloads the
annotations (about 1.8 GB, no images) to `data/repid/`. The REPID annotations are
distributed under CC BY 4.0; the underlying MIT-Adobe FiveK images are restricted to
research use and are neither downloaded nor redistributed here.

Analysis choices fixed before the votes are analysed (all in `vaguepc/config.py`):

| Choice | Value |
|---|---|
| Votes | rounds kept by the platform (main analysis); rounds discarded for low accuracy (sensitivity) |
| Items | six versions per scene; scenes with features for all six versions |
| Dimensions | exposure (mean lightness), contrast (s.d. of luminance), saturation, colour balance (distance in the $(u, v)$ plane) |
| Ideal point | median over the five expert renderings of the scene |
| Membership | ranks of the suitability (empirical distribution function) |
| Admissible weights | simplex; 20,000 Monte Carlo precisifications, fixed seed |
| Tolerance | $\varepsilon = 0.02$ (sensitivity: 0 and 0.05) |
| Order effect | estimated from control pairs; check with $\gamma = 1$ |

## Reproducing the paper

### Installation

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
```

### Usage

```bash
# tests: analytic gradients, quadrature accuracy, the two model forms and the
# recovery of the competitors' parameters
python tests/test_gradients.py
python tests/test_quadrature.py
python tests/test_forms.py
python tests/test_competitors.py

# descriptive summary of the data
python scripts/inspect_data.py

# quick end-to-end run on a subsample (pipeline check only, not for inference)
python scripts/run_analysis.py --steps all --scenes 150 --min-votes 10 --folds 2

# full empirical analysis (main group); --se adds the standard error of eta from the
# curvature of the log-likelihood at eta +/- 0.05 (Wald interval); --refine
# cross-refits the nested pairs so that the likelihood ratios compare optima;
# caffeinate keeps macOS awake, --jobs parallelises cross-validation and sensitivity fits
caffeinate -i python scripts/run_analysis.py --steps index,refine,rq1,rq1d,rq4,rq5,rq2 --refine --se --nodes 15 --jobs 3
python scripts/check_convergence.py
python scripts/describe_ties.py

# competitors for RQ2 (same folds of judges); --with-proposed cross-validates the
# proposed model again in the same run, so that its differences to the competitors get
# standard errors across judges (slow: as long as the proposed model in rq2)
caffeinate -i python scripts/run_analysis.py --steps rq2c --with-proposed --nodes 15 --jobs 3
python scripts/describe_ties.py --strengths davidson_beaver

# sensitivity to the selection of judges: descriptive check (minutes), with the same
# Davidson–Beaver strengths as the line above for the main group
python scripts/describe_ties.py --group low_accuracy
# formal check (about three days): RQ1 in the low-accuracy group
caffeinate -i python scripts/run_analysis.py --steps index,refine,rq1 --group low_accuracy --refine --se --nodes 15

# running example of the paper (numbers and figure)
python scripts/didactic_example.py

# simulation study
# (the paper reports 100 replicates per cell of the sequential generator)
python scripts/run_simulation.py --reps 100 --jobs 4 --se --mixture
```

Research questions answered by `scripts/run_analysis.py`:

| Step | Question | Output |
|---|---|---|
| `index` | distribution of the index; confounding with strength differences | `index_summary.json`, `index_pairs.csv` |
| `rq1` | is there an effect of vagueness on the tie propensity, in either direction ($\eta \ne 0$, two-sided likelihood-ratio test)? | `rq1.json` |
| `rq1d` | is the effect of vagueness explained by equivalence on the dimensions? (diagnostic: adds $\zeta\,P^{0}_{ij}$ to $\log\nu_{ij}$) | `rq1_equivalence.json` |
| `rq2` | does the model predict judgments of unseen judges better than Davidson–Beaver? (also RQ3: tie scores and calibration) | `rq2_rq3_cross_validation.json`, `rq3_calibration_*.csv` |
| `rq2c` | does the vagueness index improve the prediction of unseen judges whatever the tie mechanism? Davidson–Beaver, strength-dependent ties (Glickman, 2025) and the Rao–Kupper threshold, each without and with $\eta\,v_{ij}$; two-sided test of $\eta$ within each mechanism | `rq2_competitors.json`, `rq2_competitors_judge_loglik.npz`, `rq3_calibration_competitors_*.csv` |
| `rq4` | do dominated pairs show excess ties (penumbral test)? | `rq4.json` |
| `rq5` | are the sign and significance of $\hat\eta$ robust to the designer's choices in the construction of the index? | `rq5_sensitivity.csv` |

`scripts/describe_ties.py` tabulates tie rates by $v_{ij}$ and $P^{0}_{ij}$ and fits a
logistic approximation of the tie event (`ties_by_p0_v*.csv`, `ties_logit*.json`), used
with `rq1d` to separate vagueness from equivalence on the dimensions and, in the
low-accuracy group, as a descriptive check of judge selection. It also checks the
direction of the answer (`direction_by_v*.csv`): under the mixture alternative a vague
pair is sometimes answered at random, so the weaker item would win more often as
$v_{ij}$ grows; under the proposed model the direction does not depend on $v_{ij}$.

In `rq2c`, the strength-dependent ties of Glickman (2025) add $\lambda\,m_{ij}$ to
$\log\nu_{ij}$, with $m_{ij} = (\theta_i + \theta_j)/2$ the mean strength of the pair;
strengths are centred within each scene, so $m_{ij}$ is relative to the scene. Glickman's
strength-dependent order effect is left out, because each real pair appears in a single
orientation and the order effect is fixed by the control pairs (P11). In the
Rao–Kupper threshold model, $P(i \succ j) = \operatorname{expit}(a - h_{ij})$ and
$P(j \succ i) = \operatorname{expit}(-a - h_{ij})$, with $a = \log\gamma + d_{ij}$ and
margin $\log h_{ij} = \log h_0 + \eta\,v_{ij}$, so vagueness widens the margin of
indistinguishability. None of the competitors has judge sharpness.

`scripts/check_convergence.py` checks that no point with $\eta = 0$ obtained from any
stored fit beats the stored null fit (`convergence_check.json`).

`scripts/didactic_example.py` computes the running example of the paper (four versions
of a photograph on two dimensions) and draws `results/didactic_example.png`.

`scripts/run_simulation.py` answers RQ1 (size and power) and RQ6 (ranking recovery,
Kendall $\tau$) under known parameters and studies misspecification between the
sequential and mixture models.

Results are written to `results/<group>/`. Fitted models are stored in
`results/<group>/fits/` and reused as warm starts; delete a file there to refit.
The fits behind the paper are versioned in this repository, so the reported numbers
and `scripts/check_convergence.py` can be checked without refitting (the full analysis
took about 8.7 days); interrupted fits (`*.partial.npz`) are not versioned.

**Runtime.** The full main group has 1,848,981 votes on real pairs, 13,467 judges and
4,931 scenes. The running time of every fit and step is written to
`results/<group>/timings.json`, and the machine and library versions to
`environment.json`. Fits started from a previous solution are much faster than the
first fit. Each parallel job needs about 3 GB of memory. Progress is printed every 25
evaluations, and an interrupted fit resumes from `fits/<name>.partial.npz`.
Cross-validation is the most expensive step.
The full simulation factorial is much more expensive; reduce `--reps` or the factors in
`FACTORS` if needed.

## Reproducibility

* Data at a pinned revision; every analysis choice in `vaguepc/config.py`.
* Fixed seeds: `SEED = 20261031` in `vaguepc/config.py` for the Monte Carlo
  precisifications and the folds; in the simulation, replicate `r` of cell `c` uses
  `SEED + 10000 * c + r`, recorded in the `seed` column of
  `results/simulation/replications.csv`.
* The vagueness index uses only image features, never the votes or the aggregated
  scores (`mos`) of the source data.
* Each fit reports convergence, the largest free-parameter gradient and a quadrature
  check with 21 nodes (`quadrature_check` in `rq1.json`).
* Every run writes `environment.json` (machine, operating system, CPU, memory, Python
  and library versions, git commit, data revision) and `timings.json` (seconds spent on
  data preparation, the vagueness index, each fit and each step). Fit summaries report
  iterations, objective evaluations and wall-clock time; simulation rows report the
  time and iterations of every fit.
* The stored results were produced before this repository was created, so their
  `environment.json` files record `git_commit: null`; they correspond to the initial
  commit of the repository (`vaguepc` 0.1.0). The competitors of RQ2 (`rq2c`) were run
  later, with the commit that added them; their environment is in
  `results/main/environment_rq2c.json`, whose `git_commit` field records the commit the
  code was based on (the competitors themselves were committed right after the run).

## Repository structure

```
vaguepc/        library: api (public interface), config, data, vagueness, model,
                evaluation, simulation
scripts/        download, data summary, empirical analysis, convergence check,
                descriptive tables, running example, simulation study
tests/          gradient, quadrature, model-form and public-interface checks
data/           downloaded data (not versioned)
results/        outputs
```

## Citation and license

The code is released under the MIT license (see `LICENSE`): anyone may use, copy,
modify and distribute it, for any purpose, provided the copyright notice is kept.
Citation of the paper to be added.

"""Analysis configuration.

Every modelling and analysis choice is defined here, so that the whole set can be
frozen before the votes are analysed (the covariates that explain vagueness must be
independent of the observed outcomes) and reported together with the results.
Values flagged "provisional" may still change before the analysis is final.

The data directory can be overridden with the environment variable VAGUEPC_DATA.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("VAGUEPC_DATA", REPO_ROOT / "data" / "repid"))
MARKUP_DIR = DATA_DIR / "markup"                    # raw votes, one row per judgment
FEATURES_FILE = DATA_DIR / "processed_markup.csv"   # image features per version
CACHE_DIR = REPO_ROOT / "cache"
RESULTS_DIR = REPO_ROOT / "results"

# ------------------------------------------------------------------ data source
# REPID / DEAR (Plohotnuk et al., arXiv:2512.05209), Hugging Face dataset, pinned revision.
REPID_REPO = "vsevolodpl/REPID"
REPID_REVISION = "62b05892a8b5344fa5fd2d321120a314b071ae97"
REPID_FILES = [
    "README.md", "LICENSE.md", "LicenseAdobe*.txt", "filesAdobe*.txt",
    "processed_markup.csv", "train_processed_markup.csv", "test_processed_markup.csv",
    "raw_markup.tsv", "raw_subsample_markup.tsv", "markup/*", "adobe5k_metadata/*",
]

# ---------------------------------------------------------------- items and votes
# Each scene has six items: Photoshop "Auto" rendering (folder "original") and five
# expert renderings. Scenes that include extra "extreme style" versions are excluded.
VERSIONS = ["original", "tiff16_a", "tiff16_b", "tiff16_c", "tiff16_d", "tiff16_e"]
EXPERT_VERSIONS = VERSIONS[1:]

# Inclusion rule: votes from rounds kept by the platform form the main group (main
# analysis); votes from rounds discarded for low accuracy on control pairs form the
# low-accuracy group (sensitivity analysis of the vagueness effect).
LOW_ACCURACY_PREFIXES = ("BAD_", "low_accuracy/")
GROUP_MAIN = "main"
GROUP_LOW_ACCURACY = "low_accuracy"

# ------------------------------------------------------------------- dimensions
# The comparative predicate ("which image is preferable?") is decomposed into four
# dimensions, all of ideal-point type. Each maps to columns of processed_markup.csv;
# a dimension with two columns uses the Euclidean distance in their plane.
DIMENSIONS = {
    "exposure": ["lightness"],                 # mean lightness
    "contrast": ["std"],                       # standard deviation of luminance (RMS contrast)
    "saturation": ["saturation"],              # mean saturation
    "colour_balance": ["chroma_u", "chroma_v"],  # global colour cast in the (u, v) plane
}
# Sensitivity variant: colour temperature measured by the u component only.
DIMENSIONS_TEMPERATURE_U = {**DIMENSIONS, "colour_balance": ["chroma_u"]}

# ------------------------------------------------------------- vagueness index
MEMBERSHIP = "ranks"          # ranks | linear | gaussian (strictly increasing in suitability)
WEIGHT_SET = "simplex"        # simplex | bounded  (admissible precisifications W)
EPSILON = 0.02                # indistinguishability tolerance on the membership scale (decided)
EPSILON_GRID = [0.0, 0.02, 0.05]   # sensitivity grid (decided)
BOUNDED_WEIGHTS = (0.10, 0.50)     # per-dimension bounds of the "bounded" W variant (provisional)
N_WEIGHTS = 20000             # Monte Carlo precisifications; s.e. of each fraction <= 1/(2*sqrt(M))
SEED = 20261031

# ----------------------------------------------------------------- order effect
# Each real pair is shown in a single orientation, so the order effect gamma is only
# weakly identified by real pairs. Default: estimated from control pairs (identical
# images, equal strengths), where P(left)/P(right) = gamma; refit with gamma = 1 as a check.
GAMMA_MODE = "controls"       # controls | one | estimate

# ------------------------------------------------------------------- estimation
N_NODES = 11                  # adaptive Gauss–Hermite nodes for log(beta_r); 11 nodes keep the per-judge
                              # error near 1e-4 (tests/test_quadrature.py)
RIDGE = 1e-4                  # light ridge penalty on strengths (identification, Ford's condition)
TAU_START = 0.3
# Stopping rules. Likelihood ratios for eta are of the order of 10 log-likelihood units on
# about 1.8 million votes, so fits must be accurate to well below one unit: the relative
# tolerance FIT_FTOL times |log L| (about 1.5e6) is about 1.5e-8 per iteration.
# On the full data L-BFGS-B rarely meets FIT_FTOL: after the first run it crawls (about
# 0.001 log-likelihood units per 25 evaluations of 10 s), so runs after the first are
# capped at FIT_MAXITER_LATER iterations and the fit stops when a whole run improves the
# objective by less than FIT_TOL, met or not the optimiser's own criterion.
FIT_ROUNDS = 6                # maximum L-BFGS-B runs (each restarts the quasi-Newton memory)
FIT_TOL = 0.05                # stop when a run after the first improves the objective by less than this
FIT_MAXITER_LATER = 300       # iteration cap of the runs after the first
FIT_FTOL = 1e-14
FIT_GTOL = 1e-5
FIT_MAXCOR = 30
REFINE_CYCLES = 3             # cross-refits of nested pairs (alternative <-> null) with --refine
STRENGTH_DEGREE = 2           # strength term of the proposed model: g(d) = sum_k c_k (1 - exp(-(d/s_k)^2)), d = theta_i - theta_j
STRENGTH_SCALES = (0.5, 1.5)  # scales s_k of the bounded basis functions

# ------------------------------------------------------------------- evaluation
N_FOLDS = 10                  # cross-validation folds of judges, stratified by activity
DELTA_MARGIN = 0.20           # equivalence margin for the dominated-pair test (log scale; decided: tie propensity of dominated pairs within exp(+-0.20), about 0.82 to 1.22 times)
ALPHA = 0.05
RQ6_MARGIN = 0.02              # non-inferiority margin for Kendall tau, proposed minus Davidson–Beaver (provisional)

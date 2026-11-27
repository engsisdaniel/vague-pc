"""vaguepc: paired comparisons with ties explained by the vagueness of the comparative predicate.

Public interface
----------------
vagueness_index  Pairwise vagueness index from suitability scores on F dimensions.
VaguePC          Fit, test and predict with the model (see ``vaguepc.api``).

Modules
-------
api         Public, domain-agnostic interface (vagueness_index, VaguePC).
config      Single place for every analysis choice (frozen before the votes are opened).
data        Reading and preparation of the REPID votes and image features.
vagueness   Pairwise vagueness index built from admissible precisifications.
model       Davidson–Beaver extension with vagueness-dependent tie propensity and
            judge-level sharpness; mixture alternative; estimation and tests.
evaluation  Cross-validation by judge, out-of-sample log score, tie scores, calibration.
simulation  Data generator and simulation study.
"""
__version__ = "0.1.0"

from .api import VaguePC, vagueness_index  # noqa: E402

__all__ = ["VaguePC", "vagueness_index"]

"""dimuon_anchor — shared physics, detector-response family, and metrics.

This package is the single source of truth for:
  * four-vector conventions and resonance reference lines  (physics.py)
  * the physically-motivated detector response family R(y|x)  (detector.py)
  * analysis-facing agreement metrics                       (metrics.py)

Downstream workstreams import from here and must not fork these definitions.
"""
from .physics import (
    M_MU, RESONANCES, SIGNAL_WINDOWS, Resonance,
    muons_from_kinematics, kin_from_muons, sum_four, mass_of, y_of,
    dimuon_from_muons, dimuon_from_kinematics, lorentz_boost_dimuon, wrap_phi,
    rebuild_at_mass_4vec, rescale_mass_4vec, rebuild_at_mass_4vec_from_kin,
    rest_frame_directions, pair_observables_from_muons,
)
from .detector import DetectorConfig, SyntheticDetector, apply_response, efficiency
from .metrics import (
    ks_1d, ks_scan_2d, wasserstein_1d, chi2_ndf, tail_ratio,
    summary_agreement, mre,
)

__all__ = [
    "M_MU", "RESONANCES", "SIGNAL_WINDOWS", "Resonance",
    "muons_from_kinematics", "kin_from_muons", "sum_four", "mass_of", "y_of",
    "dimuon_from_muons", "dimuon_from_kinematics", "lorentz_boost_dimuon",
    "wrap_phi",
    "rebuild_at_mass_4vec", "rescale_mass_4vec", "rebuild_at_mass_4vec_from_kin",
    "rest_frame_directions", "pair_observables_from_muons",
    "DetectorConfig", "SyntheticDetector", "apply_response", "efficiency",
    "ks_1d", "ks_scan_2d", "wasserstein_1d", "chi2_ndf", "tail_ratio",
    "summary_agreement", "mre",
]

from .neural_response import (NeuralResponse, dimuon_mass, reco_fourvec,
                              soft_core_sigma, wrap_torch)

__all__ += ["NeuralResponse", "dimuon_mass", "reco_fourvec",
            "soft_core_sigma", "wrap_torch"]

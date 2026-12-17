"""The physically-motivated detector response family R(y | x).

WHY THIS FILE EXISTS
--------------------
The project's real dataset (CMS Run2012 open data) contains reconstructed muons
only: there is no generator-level truth and no paired simulation anywhere on
this machine (verified). To study *identifiability* and the *information budget*
of a response model we therefore need a controlled detector whose truth is
known. This module defines that detector family.

HONESTY CONTRACT
----------------
* This is a **synthetic** detector. It is never to be described as the CMS
  detector.
* Its parameters are **not free knobs**: they are constrained by published CMS
  muon performance and are further anchored on this dataset's resonance lines
  (see docs/response/anchoring.md). The anchoring workstream fits
  `DetectorConfig` fields to real J/psi, Upsilon and Z peak shapes.
* Its structure is chosen so that the response is *additive noise in
  (log pT, eta, phi)* up to explicitly labelled non-additive pieces. That
  structure is what the identifiability analysis exploits, so it must not be
  silently changed.

STRUCTURE
---------
For a muon with truth kinematics x = (pt, eta, phi, q):

  pt_reco   = pt * (1 + s0 + s_q*q + s_evt + eps_pt)
  eta_reco  = eta + eps_eta
  phi_reco  = phi + eps_phi

with

  eps_pt ~ (1 - f_tail) N(0, sig) + f_tail * N(0, k*sig),  sig = sig_rel(pt, eta)
  sig_rel(pt, eta) = sqrt(a(eta)^2 + (b*pt)^2),  a(eta) = a0*(1 + slope*eta^2)
  eps_eta ~ N(0, sigma_eta),  eps_phi ~ N(0, sigma_phi)

`s0` is an overall momentum scale, `s_q` a charge-dependent (alignment) bias,
`s_evt` a per-event common-mode scale fluctuation shared by all muons of one
event (B-field/alignment), and `f_tail`/`k` produce the non-Gaussian tail.

Acceptance: muons are lost with a turn-on probability near |eta| = eta_max and
below a pT threshold, which is a genuinely NON-additive, NON-invertible piece
of the response.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields, replace

import numpy as np


@dataclass
class DetectorConfig:
    """Parameters of the synthetic detector. All relative quantities are fractional."""

    # --- momentum resolution: sig_rel = sqrt(a(eta)^2 + (b*pt)^2)
    res_a0: float = 0.0125          # |eta| -> 0 multiple-scattering floor
    res_a_eta_slope: float = 0.18   # a(eta) = a0 * (1 + slope * eta^2)
    res_b: float = 1.6e-4           # linear-in-pt curvature/tracker term

    # --- non-Gaussian tails (multiplicative, symmetric)
    tail_frac: float = 0.045
    tail_scale: float = 3.2

    # --- angular resolution
    sigma_eta: float = 2.0e-4
    sigma_phi: float = 3.0e-4

    # --- systematic biases
    scale: float = 0.0              # overall multiplicative momentum scale
    q_bias: float = 4.0e-4          # charge-dependent scale bias (alignment)
    common_mode_sigma: float = 6.0e-4  # per-event common scale fluctuation

    # --- acceptance / efficiency (non-additive, non-invertible)
    eta_max: float = 2.4
    eta_edge_width: float = 0.05    # turn-off width beyond eta_max
    pt_min: float = 3.5
    pt_edge_width: float = 0.4

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DetectorConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def replaced(self, **kw) -> "DetectorConfig":
        return replace(self, **kw)

    # ---- derived quantities -------------------------------------------------
    def sigma_rel(self, pt, eta):
        """Per-muon relative momentum resolution (before tail inflation)."""
        pt = np.asarray(pt, dtype=np.float64)
        eta = np.asarray(eta, dtype=np.float64)
        a = self.res_a0 * (1.0 + self.res_a_eta_slope * eta * eta)
        return np.sqrt(a * a + (self.res_b * pt) ** 2)


def _sample_tail_gauss(rng, sigma, frac, scale, size):
    """Symmetric Gaussian mixture: narrow core + inflated tail component."""
    core = rng.standard_normal(size)
    is_tail = rng.random(size) < frac
    factor = np.where(is_tail, scale, 1.0)
    return core * factor * sigma


def efficiency(pt, eta, cfg: DetectorConfig):
    """Acceptance probability of a muon with given truth kinematics."""
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    aeta = np.abs(eta)
    # smooth step down beyond eta_max: 1 inside, 0 well outside
    eta_eff = 1.0 / (1.0 + np.exp((aeta - cfg.eta_max) / max(cfg.eta_edge_width, 1e-9)))
    eta_eff = np.where(aeta <= cfg.eta_max - cfg.eta_edge_width, 1.0,
                       np.where(aeta >= cfg.eta_max + 6 * cfg.eta_edge_width, 0.0, eta_eff))
    # smooth pT turn-on
    pt_eff = 1.0 / (1.0 + np.exp(-(pt - cfg.pt_min) / max(cfg.pt_edge_width, 1e-9)))
    pt_eff = np.where(pt >= cfg.pt_min + 6 * cfg.pt_edge_width, 1.0,
                      np.where(pt <= cfg.pt_min - 6 * cfg.pt_edge_width, 0.0, pt_eff))
    return eta_eff * pt_eff


def apply_response(cfg: DetectorConfig, truth: dict, rng: np.random.Generator,
                   event_ids=None) -> dict:
    """Apply the detector response to truth-level muons.

    Parameters
    ----------
    truth : dict with keys 'pt', 'eta', 'phi', 'q' (1-D float arrays, same length)
    event_ids : optional array used to draw the per-event common-mode fluctuation

    Returns
    -------
    dict with truth + reco columns and a boolean 'pass' mask. Rows failing the
    acceptance are retained (pass=False) so that efficiency is measurable; call
    the returned reco arrays only where pass is True.
    """
    pt = np.asarray(truth["pt"], dtype=np.float64)
    eta = np.asarray(truth["eta"], dtype=np.float64)
    phi = np.asarray(truth["phi"], dtype=np.float64)
    q = np.asarray(truth.get("q", np.where(np.arange(pt.size) % 2 == 0, 1, -1)),
                   dtype=np.float64)
    n = pt.size
    if event_ids is None:
        evt = np.arange(n)
    else:
        evt = np.asarray(event_ids)

    # per-event common-mode scale fluctuation
    uniq, inv = np.unique(evt, return_inverse=True)
    common = rng.standard_normal(uniq.size) * cfg.common_mode_sigma
    s_evt = common[inv]

    sig = cfg.sigma_rel(pt, eta)
    eps_pt = _sample_tail_gauss(rng, sig, cfg.tail_frac, cfg.tail_scale, n)
    eps_eta = rng.standard_normal(n) * cfg.sigma_eta
    eps_phi = rng.standard_normal(n) * cfg.sigma_phi

    pt_reco = pt * (1.0 + cfg.scale + cfg.q_bias * q + s_evt + eps_pt)
    eta_reco = eta + eps_eta
    phi_reco = (phi + eps_phi + np.pi) % (2.0 * np.pi) - np.pi

    pass_acc = (rng.random(n) < efficiency(pt, eta, cfg)) & (pt_reco > 0.0)
    return {
        "pt": pt, "eta": eta, "phi": phi, "q": q.astype(np.int8),
        "pt_reco": pt_reco, "eta_reco": eta_reco, "phi_reco": phi_reco,
        "pass": pass_acc,
        "resid_pt": (pt_reco - pt) / pt,
        "resid_eta": eta_reco - eta,
        "resid_phi": (phi_reco - phi + np.pi) % (2.0 * np.pi) - np.pi,
    }


class SyntheticDetector:
    """Convenience wrapper: config + reproducible RNG + sampling of the response."""

    def __init__(self, cfg: DetectorConfig | None = None, seed: int = 0):
        self.cfg = cfg or DetectorConfig()
        self.rng = np.random.default_rng(seed)

    def respond(self, truth: dict, event_ids=None) -> dict:
        return apply_response(self.cfg, truth, self.rng, event_ids=event_ids)

    @property
    def log_pt_additive(self) -> bool:
        """Whether the response is exactly additive noise in log pT.

        True only if the resolution is pT-independent and the tail component is
        absent -- these are the conditions the identifiability analysis tests.
        """
        return (self.cfg.res_b == 0.0) and (self.cfg.tail_frac == 0.0)

"""Paired-data generation for the response model R(y|x).

HONESTY CONTRACT (project fact, verified)
-----------------------------------------
This project has **no generator-level truth and no Monte Carlo**. Every "pair"
produced here is a pair from the *synthetic* detector in
``code/otus_core/detector.py`` -- a controlled stand-in whose parameters are
anchored on real resonance lines. It is NEVER real paired data and must be
labelled as synthetic in every downstream claim.

Coordinates (frozen by INTERFACES.md Sec.3)
-------------------------------------------
  a = (pt_reco - pt_true)/pt_true
  b = eta_reco - eta_true
  c = wrap(phi_reco - phi_true)
  d = q_reco * q_true          (charge flip indicator, separate binary head)
  x = (pt_true, eta_true, q_true)   (phi_true never conditions the density)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from otus_core.detector import DetectorConfig, SyntheticDetector
from otus_core.physics import RESONANCES, dimuon_from_kinematics, kin_from_muons, lorentz_boost_dimuon


def wrap_phi(d):
    return (np.asarray(d, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


# --------------------------------------------------------------------------- #
# truth proposal for single muons
# --------------------------------------------------------------------------- #
@dataclass
class TruthSpec:
    """Proposal used only to *cover* the conditioning domain, not a physics claim.

    A conditional density p(a,b,c|x) is proposal-independent inside the covered
    domain, so this choice does not bias R(y|x); it only controls coverage.
    """

    pt_min: float = 3.2
    pt_max: float = 150.0
    pt_anchor_frac: float = 0.45     # fraction in the low-pT anchor window
    pt_anchor_max: float = 20.0
    eta_max: float = 2.5             # includes margin beyond the 2.4 acceptance edge
    eta_edge_frac: float = 0.35      # oversample |eta| in [eta_edge_lo, eta_max]
    eta_edge_lo: float = 2.0
    y_max: float = 2.5               # only used by resonance-pair helpers

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TruthSpec":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def sample_truth(n: int, rng: np.random.Generator, spec: TruthSpec) -> dict:
    """Draw truth muons covering the domain. event_id pairs muons two-by-two."""
    n = int(n)
    u = rng.random(n)
    pt = np.empty(n, dtype=np.float64)
    m = u < spec.pt_anchor_frac
    pt[m] = np.exp(rng.uniform(np.log(spec.pt_min), np.log(spec.pt_anchor_max), int(m.sum())))
    pt[~m] = np.exp(rng.uniform(np.log(spec.pt_anchor_max), np.log(spec.pt_max), int((~m).sum())))
    edge = rng.random(n) < spec.eta_edge_frac
    eta = np.where(edge,
                   rng.uniform(spec.eta_edge_lo, spec.eta_max, n) * rng.choice([-1.0, 1.0], n),
                   rng.uniform(-spec.eta_max, spec.eta_max, n))
    phi = rng.uniform(-np.pi, np.pi, n)
    q = rng.choice([-1.0, 1.0], n)
    event_id = np.arange(n) // 2
    return {"pt": pt, "eta": eta, "phi": phi, "q": q, "event_id": event_id}


def make_pairs(det_cfg: DetectorConfig, truth_spec: TruthSpec, n_pairs: int, seed: int) -> dict:
    """Synthetic (truth, reco) muon pairs with an explicit reproducibility seed.

    Returns float64 arrays; each row is one paired muon measurement.
    `pass_` is the detector acceptance mask (see detector.py).  NOTE: the
    acceptance depends on *truth* kinematics only, so conditioning on `pass_`
    does not change p(a,b,c|x) -- verified numerically in
    ``results/response/synthetic_audit.json``.
    """
    rng = np.random.default_rng(seed)
    truth = sample_truth(int(n_pairs), rng, truth_spec)
    det = SyntheticDetector(det_cfg, seed=int(seed) + 10007)
    out = det.respond(truth, event_ids=truth["event_id"])
    a = (out["pt_reco"] - out["pt"]) / out["pt"]
    b = out["eta_reco"] - out["eta"]
    c = wrap_phi(out["phi_reco"] - out["phi"])
    flip = (out["q"] != truth["q"]).astype(np.int8)  # synthetic detector: never flips
    return {
        "pt": out["pt"].astype(np.float64), "eta": out["eta"].astype(np.float64),
        "phi": out["phi"].astype(np.float64), "q": out["q"].astype(np.float64),
        "pt_reco": out["pt_reco"].astype(np.float64),
        "eta_reco": out["eta_reco"].astype(np.float64),
        "phi_reco": out["phi_reco"].astype(np.float64),
        "q_reco": out["q"].astype(np.float64),
        "a": a, "b": b, "c": c, "flip": flip,
        "pass_": out["pass"].astype(bool),
        "event_id": truth["event_id"],
    }


# --------------------------------------------------------------------------- #
# resonance-pair truth (for anchor comparison and end-to-end closure only)
# --------------------------------------------------------------------------- #
def sample_resonance_pairs(name: str, n: int, rng: np.random.Generator,
                           pt_lo: float = 1.0, pt_hi: float = 30.0,
                           y_max: float = 2.4) -> dict:
    """Truth dimuons from an exact resonance decay (physics.lorentz_boost_dimuon).

    This is a *truth-level generator used for closure tests*, not a claim about
    the real sample's truth distribution.
    """
    res = RESONANCES[name]
    n = int(n)
    pair_pt = np.exp(rng.uniform(np.log(pt_lo), np.log(pt_hi), n))
    y = rng.uniform(-y_max, y_max, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    m = np.full(n, res.mass)
    eta_cm = rng.uniform(-1.3, 1.3, n)
    phi_cm = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = lorentz_boost_dimuon(pair_pt, y, phi, m, eta_cm, phi_cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    return {
        "pt1": k1["pt"], "eta1": k1["eta"], "phi1": k1["phi"],
        "pt2": k2["pt"], "eta2": k2["eta"], "phi2": k2["phi"],
        "q1": np.where(np.arange(n) % 2 == 0, 1.0, -1.0),
        "q2": np.where(np.arange(n) % 2 == 0, -1.0, 1.0),
        "m_truth": m, "pair_pt": pair_pt, "pair_y": y,
        "event_id": np.arange(n),
    }


def respond_pairs(det_cfg: DetectorConfig, truth_pairs: dict, seed: int) -> dict:
    """Apply the synthetic detector to both muons of each resonance pair."""
    n = truth_pairs["pt1"].size
    flat = {
        "pt": np.concatenate([truth_pairs["pt1"], truth_pairs["pt2"]]),
        "eta": np.concatenate([truth_pairs["eta1"], truth_pairs["eta2"]]),
        "phi": np.concatenate([truth_pairs["phi1"], truth_pairs["phi2"]]),
        "q": np.concatenate([truth_pairs["q1"], truth_pairs["q2"]]),
    }
    ev = np.concatenate([truth_pairs["event_id"], truth_pairs["event_id"]])
    det = SyntheticDetector(det_cfg, seed=int(seed) + 20011)
    out = det.respond(flat, event_ids=ev)
    half = n
    return {
        "pt1_reco": out["pt_reco"][:half], "eta1_reco": out["eta_reco"][:half],
        "phi1_reco": out["phi_reco"][:half],
        "pt2_reco": out["pt_reco"][half:], "eta2_reco": out["eta_reco"][half:],
        "phi2_reco": out["phi_reco"][half:],
        "pass1": out["pass"][:half], "pass2": out["pass"][half:],
    }


def reco_dimuon_mass(d: dict, tag: str = "") -> np.ndarray:
    """Invariant mass from reco columns of a pair dict."""
    return dimuon_from_kinematics(
        d[f"pt1{tag}"], d[f"eta1{tag}"], d[f"phi1{tag}"],
        d[f"pt2{tag}"], d[f"eta2{tag}"], d[f"phi2{tag}"])["m"]


def core_sigma(x: np.ndarray, frac: float = 0.1587) -> float:
    """Robust Gaussian-core sigma from quantiles (background-free synthetic case)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 100:
        return float("nan")
    lo, hi = np.quantile(x, [frac, 1.0 - frac])
    return float(0.5 * (hi - lo))

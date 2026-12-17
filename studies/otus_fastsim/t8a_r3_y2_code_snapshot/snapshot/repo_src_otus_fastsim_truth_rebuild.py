# -*- coding: utf-8 -*-
"""Exact-mass rebuild of an observed dimuon pair (T8a U0.2).

Provenance of the copied code
-----------------------------
source (1)  dimuon_anchor/code/otus_core/physics.py
            sha256 56FCA246B2005D54DE97D232569288A0ADD3DD0DB4B9834DABE0C5FDEF14CA0E
            copied 2026-11-07
source (2)  dimuon_anchor/code/ml/fit_anchors_v2.py
            sha256 8CD4A1F99ECC4800654F7A1A631C35473512F48903E6D24D91F7810B9EB3EB24
            copied 2026-11-07

Copied verbatim from source (1), lines 20-108 and 248-335:
    M_MU, wrap_phi, _arr, muons_from_kinematics, kin_from_muons, sum_four,
    mass_of, y_of, pair_observables_from_muons, _boost4, rescale_mass_4vec,
    rebuild_at_mass_4vec (= rebuild_at_mass_4vec_from_kin).
Copied in spirit from source (2), class TruthMixture.__init__ (lines 127-159):
    only the "observed pair -> rebuild at a given mass, keep the charges"
    part.  The mass range selection (load_kinematics), KIN_SPLIT and KIN_CAP
    of that class are deliberately NOT copied (T8a U0.2).

What the rebuild preserves
--------------------------
The pair velocity (hence the pair rapidity and azimuth) and the rest-frame
decay angles are preserved exactly.  The pair momentum -- and therefore the
pair pT -- scales by m0/m.  It is the pair *velocity* that is invariant, not
the pair momentum; the per-muon pT is scaled to match that.

The construction is round-trip safe by algebra: steps 2 and 4 of
rescale_mass_4vec use the same boost routine, so a pair already at m0 is
returned unchanged.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "MASSES",
    "M_MU",
    "boost_rest_frame",
    "kin_from_muons",
    "mass_of",
    "muons_from_kinematics",
    "pair_observables_from_muons",
    "rebuild_at_mass_4vec",
    "rebuild_pairs",
    "rescale_mass_4vec",
    "rest_frame_direction",
    "sum_four",
    "wrap_phi",
    "y_of",
]

M_MU = 0.1056583755  # GeV, PDG muon mass (source (1) M_MU)

#: PDG 2024 masses in GeV, copied from source (1) RESONANCES.
MASSES = {
    "jpsi": 3.096900,
    "psi2s": 3.686097,
    "ups1s": 9.46030,
    "ups2s": 10.02326,
    "ups3s": 10.3551,
    "z": 91.1876,
}

FOUR_VEC_KEYS = ("px", "py", "pz", "e")


# --------------------------------------------------------------------------- #
# primitive conversions (verbatim from source (1))
# --------------------------------------------------------------------------- #
def wrap_phi(d):
    """Wrap an angle difference into (-pi, pi]."""
    return (d + np.pi) % (2.0 * np.pi) - np.pi


def _arr(x):
    return np.atleast_1d(np.asarray(x, dtype=np.float64))


def muons_from_kinematics(pt, eta, phi, mass=M_MU):
    """(pt, eta, phi, mass) -> four-vector dict, all entries float64 arrays."""
    pt, eta, phi = _arr(pt), _arr(eta), _arr(phi)
    mass = np.broadcast_to(_arr(mass), pt.shape)
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    e = np.sqrt(px * px + py * py + pz * pz + mass * mass)
    return {"px": px, "py": py, "pz": pz, "e": e}


def kin_from_muons(mu):
    """Four-vector dict -> (pt, eta, phi, mass) dict."""
    px, py, pz, e = mu["px"], mu["py"], mu["pz"], mu["e"]
    pt = np.hypot(px, py)
    p = np.sqrt(px * px + py * py + pz * pz)
    eta = np.arctanh(np.clip(pz / np.maximum(p, 1e-12), -0.999999999, 0.999999999))
    phi = np.arctan2(py, px)
    mass = np.sqrt(np.clip(e * e - p * p, 0.0, None))
    return {"pt": pt, "eta": eta, "phi": phi, "mass": mass}


def sum_four(mu_a, mu_b):
    """Sum of two four-vector dicts."""
    return {k: mu_a[k] + mu_b[k] for k in FOUR_VEC_KEYS}


def mass_of(mu):
    """Invariant mass of a four-vector dict."""
    return np.sqrt(
        np.clip(mu["e"] ** 2 - mu["px"] ** 2 - mu["py"] ** 2 - mu["pz"] ** 2, 0.0, None)
    )


def y_of(mu):
    """Rapidity of a four-vector dict (numerically safe)."""
    r = np.clip(mu["pz"] / np.maximum(mu["e"], 1e-12), -0.999999999, 0.999999999)
    return 0.5 * np.log((1.0 + r) / (1.0 - r))


def pair_observables_from_muons(mu1, mu2):
    """Pair (m, pt, y, phi) from two muon four-vector dicts."""
    px = np.asarray(mu1["px"]) + np.asarray(mu2["px"])
    py = np.asarray(mu1["py"]) + np.asarray(mu2["py"])
    pz = np.asarray(mu1["pz"]) + np.asarray(mu2["pz"])
    e = np.asarray(mu1["e"]) + np.asarray(mu2["e"])
    pt = np.hypot(px, py)
    r = np.clip(pz / np.maximum(e, 1e-12), -0.999999999, 0.999999999)
    m2 = np.clip(e * e - px * px - py * py - pz * pz, 0.0, None)
    return {
        "m": np.sqrt(m2),
        "pt": pt,
        "y": 0.5 * np.log((1 + r) / (1 - r)),
        "phi": np.arctan2(py, px),
    }


# --------------------------------------------------------------------------- #
# boosts and the exact-mass rebuild (verbatim from source (1), lines 261-335)
# --------------------------------------------------------------------------- #
def _boost4(mu, beta, gamma):
    """Exact Lorentz boost of a four-vector dict by velocity beta.

    Forward (this function) is the inverse of _boost4 with (-beta, gamma):
        E' = g (E + b.p)
        p' = p + (g-1)(b.p)/b^2 * b + g b E
    """
    pv = np.stack(
        [np.asarray(mu["px"]), np.asarray(mu["py"]), np.asarray(mu["pz"])], axis=-1
    )
    e = np.asarray(mu["e"])
    b2 = (beta ** 2).sum(axis=-1)
    bdotp = (beta * pv).sum(axis=-1)
    coef = np.where(b2 > 1e-23, (gamma - 1.0) * bdotp / np.maximum(b2, 1e-23), 0.0)
    p_lab = pv + coef[..., None] * beta + (gamma * e)[..., None] * beta
    e_lab = gamma * (e + bdotp)
    return {"px": p_lab[..., 0], "py": p_lab[..., 1], "pz": p_lab[..., 2], "e": e_lab}


def _pair_boost(mu1, mu2):
    """(beta, gamma) of the pair rest frame, as used by rescale_mass_4vec."""
    P = sum_four(mu1, mu2)
    Pv = np.stack([P["px"], P["py"], P["pz"]], axis=-1)
    m2 = np.maximum(P["e"] ** 2 - (Pv ** 2).sum(axis=-1), 1e-12)
    m_p = np.sqrt(m2)
    beta = Pv / np.maximum(P["e"], 1e-12)[..., None]
    gamma = P["e"] / m_p
    return beta, gamma, m_p


def boost_rest_frame(mu1, mu2):
    """Both muons in the dimuon rest frame (used for diagnostics and kernels)."""
    beta, gamma, _ = _pair_boost(mu1, mu2)
    return _boost4(mu1, -beta, gamma), _boost4(mu2, -beta, gamma)


def rest_frame_direction(mu1, mu2):
    """Unit three-vectors of both muons in the pair rest frame."""
    r1, r2 = boost_rest_frame(mu1, mu2)
    out = []
    for r in (r1, r2):
        pv = np.stack([r["px"], r["py"], r["pz"]], axis=-1)
        mod = np.maximum(np.sqrt((pv ** 2).sum(axis=-1)), 1e-12)
        out.append(pv / mod[..., None])
    return out[0], out[1]


def rescale_mass_4vec(mu1, mu2, m0):
    """Rebuild a dimuon pair at invariant mass m0, staying in four-vector space.

        1. P = mu1 + mu2,  beta = P_vec/E_P,  gamma = E_P/m_PP
        2. boost both muons into P's rest frame  (exact inverse boost)
        3. scale the rest-frame momentum to |p*| = sqrt(m0^2/4 - m_mu^2)
        4. boost back with +beta
    """
    p1 = {k: np.asarray(mu1[k], dtype=np.float64) for k in FOUR_VEC_KEYS}
    p2 = {k: np.asarray(mu2[k], dtype=np.float64) for k in FOUR_VEC_KEYS}
    beta, gamma, _ = _pair_boost(p1, p2)
    r1 = _boost4(p1, -beta, gamma)
    r2 = _boost4(p2, -beta, gamma)

    def scale(r):
        pv = np.stack([r["px"], r["py"], r["pz"]], axis=-1)
        mod = np.maximum(np.sqrt((pv ** 2).sum(axis=-1)), 1e-12)
        p0 = np.sqrt(np.maximum(np.asarray(m0) ** 2 / 4.0 - M_MU ** 2, 1e-12))
        s = p0 / mod
        return {
            "px": r["px"] * s,
            "py": r["py"] * s,
            "pz": r["pz"] * s,
            "e": np.broadcast_to(np.asarray(m0) / 2.0, mod.shape),
        }

    return _boost4(scale(r1), beta, gamma), _boost4(scale(r2), beta, gamma)


def rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0):
    """Same as rescale_mass_4vec but starting from (pt, eta, phi) per muon."""
    mu1 = muons_from_kinematics(pt1, eta1, phi1)
    mu2 = muons_from_kinematics(pt2, eta2, phi2)
    return rescale_mass_4vec(mu1, mu2, m0)


rebuild_at_mass_4vec_from_kin = rebuild_at_mass_4vec

#: row-level rebuild of the (pt, eta, phi, q) pair table, as TruthMixture does it.
_N_PAIR_KEYS = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")


def rebuild_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, m0):
    """Observed pair kinematics -> truth pair exactly at mass m0.

    Mirrors the part of `TruthMixture.__init__` that is copied (source (2),
    lines 139-159): rebuild the observed pair at m0, keep the charges, and
    return the rebuilt (pt, eta, phi) per muon together with the mass
    regression guard `mass_dev = max|m - m0|`.

    Parameters
    ----------
    pt1, eta1, phi1, q1, pt2, eta2, phi2, q2:
        Flat arrays of the observed pair (data or pseudo-data), GeV/rad.
    m0:
        Target mass in GeV (scalar).

    Returns
    -------
    dict with keys "pt1", "eta1", "phi1", "pt2", "eta2", "phi2",
    "q1", "q2", "m", "pt", "y", "phi", "mass_dev".
    """
    mu1, mu2 = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0)
    k1 = kin_from_muons(mu1)
    k2 = kin_from_muons(mu2)
    obs = pair_observables_from_muons(mu1, mu2)
    return {
        "pt1": k1["pt"],
        "eta1": k1["eta"],
        "phi1": k1["phi"],
        "pt2": k2["pt"],
        "eta2": k2["eta"],
        "phi2": k2["phi"],
        "q1": np.asarray(q1, dtype=np.int8),
        "q2": np.asarray(q2, dtype=np.int8),
        "m": obs["m"],
        "pt": obs["pt"],
        "y": obs["y"],
        "phi": obs["phi"],
        "mass_dev": float(np.max(np.abs(obs["m"] - m0))) if obs["m"].size else 0.0,
    }

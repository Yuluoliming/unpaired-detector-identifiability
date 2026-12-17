"""Physics conventions: four-vectors, resonance reference lines, dimuon algebra.

DESIGN RULE (learned the hard way): there is exactly ONE internal representation
of a four-vector -- the dict ``{"px","py","pz","e"}`` of float64 arrays -- and
exactly ONE kinematic representation -- ``{"pt","eta","phi","mass"}``. Every
public function speaks these two, so a call site cannot miscount fields.

Conventions (frozen; do not fork):
  * momentum/energy in GeV, angles in radians
  * pseudorapidity eta = -ln tan(theta/2); pz = pt * sinh(eta)
  * azimuth phi in (-pi, pi]
  * muon rest mass M_MU
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

M_MU = 0.1056583755  # GeV

FOUR_VEC_KEYS = ("px", "py", "pz", "e")
KIN_KEYS = ("pt", "eta", "phi", "mass")


@dataclass(frozen=True)
class Resonance:
    name: str
    mass: float          # GeV
    width: float         # natural width, GeV
    target_region: bool = False
    role: str = ""


# PDG 2024 values. `role` documents the intended use in this project.
RESONANCES = {
    "jpsi":   Resonance("J/psi", 3.096900, 9.29e-5, False, "prompt anchor (low pT)"),
    "psi2s":  Resonance("psi(2S)", 3.686097, 2.94e-4, False, "cross-check anchor"),
    "ups1s":  Resonance("Upsilon(1S)", 9.46030, 5.40e-5, True, "TRANSFER TARGET"),
    "ups2s":  Resonance("Upsilon(2S)", 10.02326, 3.19e-5, True, "transfer diagnostic"),
    "ups3s":  Resonance("Upsilon(3S)", 10.3551, 2.05e-5, True, "transfer diagnostic"),
    "z":      Resonance("Z", 91.1876, 2.4952, False, "anchor (high pT)"),
}

# Analysis windows: wide enough to hold the full radiative tail on both sides,
# narrow enough to suppress the continuum underneath.
SIGNAL_WINDOWS = {
    "jpsi": (2.70, 3.50),
    "psi2s": (3.35, 4.05),
    "ups1s": (9.05, 9.90),
    "ups2s": (9.90, 10.20),
    "ups3s": (10.20, 10.55),
    "z": (81.0, 101.0),
}


# --------------------------------------------------------------------------- #
# primitive conversions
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
    out = {}
    for k in FOUR_VEC_KEYS:
        out[k] = mu_a[k] + mu_b[k]
    return out


def mass_of(mu):
    """Invariant mass of a four-vector dict."""
    return np.sqrt(np.clip(mu["e"] ** 2 - mu["px"] ** 2 - mu["py"] ** 2 - mu["pz"] ** 2,
                           0.0, None))


def y_of(mu):
    """Rapidity of a four-vector dict (numerically safe)."""
    r = np.clip(mu["pz"] / np.maximum(mu["e"], 1e-12), -0.999999999, 0.999999999)
    return 0.5 * np.log((1.0 + r) / (1.0 - r))


# --------------------------------------------------------------------------- #
# dimuon observables
# --------------------------------------------------------------------------- #
def dimuon_from_muons(mu1, mu2):
    """Dimuon observables from two four-vector dicts."""
    P = sum_four(mu1, mu2)
    return {
        "m": mass_of(P),
        "pt": np.hypot(P["px"], P["py"]),
        "y": y_of(P),
        "phi": np.arctan2(P["py"], P["px"]),
        "pz": P["pz"],
        "e": P["e"],
    }


def dimuon_from_kinematics(pt1, eta1, phi1, pt2, eta2, phi2, mass=M_MU):
    """Dimuon observables straight from two (pt, eta, phi) triples."""
    return dimuon_from_muons(muons_from_kinematics(pt1, eta1, phi1, mass),
                             muons_from_kinematics(pt2, eta2, phi2, mass))


def lorentz_boost_dimuon(pt, y, phi, m, eta1_cm=None, phi1_cm=None):
    """Two muons with prescribed dimuon (pt, y, phi) and exact invariant mass m.

    Method (exact, no approximation, unit-tested in code/qa_core.py):
      1. In the pair rest frame the two muons are back-to-back with
         |p*| = sqrt(m^2/4 - m_mu^2) and E* = m/2 (equal final-state masses).
      2. The rest -> lab boost has beta = P3/E, gamma = E_lab/m, with
             P_lab = (mT cosh y, pt cos phi, pt sin phi, mT sinh y),
             mT = sqrt(m^2 + pt^2).
      3. Standard boost of each muon:
             E  = gamma (E* + beta . p*)
             p  = p* + ((gamma-1)(beta . p*)/beta^2) beta + gamma beta E*

    Returns (mu1, mu2) four-vector dicts.
    """
    pt = _arr(pt)
    n = pt.size
    y = np.broadcast_to(_arr(y), (n,))
    phi = np.broadcast_to(_arr(phi), (n,))
    m_arr = np.broadcast_to(_arr(m), (n,))
    eta1_cm = np.zeros(n) if eta1_cm is None else np.broadcast_to(_arr(eta1_cm), (n,))
    phi1_cm = (np.full(n, np.pi / 2.0) if phi1_cm is None
               else np.broadcast_to(_arr(phi1_cm), (n,)))

    p_cm = np.sqrt(np.maximum(m_arr * m_arr / 4.0 - M_MU * M_MU, 1e-12))
    e_cm = m_arr / 2.0

    th = 2.0 * np.arctan(np.exp(-eta1_cm))
    u = np.stack([np.sin(th) * np.cos(phi1_cm),
                  np.sin(th) * np.sin(phi1_cm),
                  np.cos(th)], axis=1)
    p1s = p_cm[:, None] * u
    p2s = -p1s

    mT = np.sqrt(m_arr * m_arr + pt * pt)
    e_lab = mT * np.cosh(y)
    P = np.stack([pt * np.cos(phi), pt * np.sin(phi), mT * np.sinh(y)], axis=1)
    beta = P / e_lab[:, None]
    gamma = e_lab / m_arr
    b2 = (beta * beta).sum(axis=1)
    b2 = np.where(b2 < 1e-24, 1e-24, b2)

    out = []
    for ps in (p1s, p2s):
        bdotp = (beta * ps).sum(axis=1)
        coef = np.where(b2 > 1e-23, (gamma - 1.0) * bdotp / b2, 0.0)
        p_lab = ps + coef[:, None] * beta + (gamma * e_cm)[:, None] * beta
        out.append({"px": p_lab[:, 0], "py": p_lab[:, 1], "pz": p_lab[:, 2],
                    "e": gamma * (e_cm + bdotp)})
    return out[0], out[1]

def rest_frame_directions(mu1, mu2):
    """Correct rest-frame direction of muon 1 in the dimuon rest frame.

    The pair four-momentum is P = mu1 + mu2. Boost both muons into P's rest frame
    with the exact Lorentz boost, and read off (eta*, phi*) from muon 1's
    momentum there. muon 2 is back-to-back.

    WHY THIS EXISTS
        The truth construction used to feed
            eta* = 0.5*(eta1 - eta2),  phi* = phi1 - phi_pair
        straight into `lorentz_boost_dimuon`. That is the pseudorapidity difference
        in the LAB, not the decay angle in the pair rest frame. It is only correct
        when the pair has no transverse boost. In this data set the median J/psi
        pair pT is 26 GeV, so it is wrong for essentially every event: a pair built
        at pT = 25 GeV with two 12.595 GeV muons comes back as 24.97 and 0.19 GeV,
        and rotating the event about the beam axis changes the answer.
        `qa_core.py` did not catch it because it only checked the FORWARD map
        (mass, pT, rapidity reproduced), never the inverse.
    """
    p1 = {k: np.asarray(mu1[k], dtype=np.float64) for k in ("px", "py", "pz", "e")}
    p2 = {k: np.asarray(mu2[k], dtype=np.float64) for k in ("px", "py", "pz", "e")}
    P = {k: p1[k] + p2[k] for k in p1}
    Pv = np.stack([P["px"], P["py"], P["pz"]], axis=-1)
    m2 = np.maximum(P["e"] ** 2 - (Pv ** 2).sum(axis=-1), 1e-12)
    m = np.sqrt(m2)
    beta = Pv / P["e"][..., None]
    b2 = (beta ** 2).sum(axis=-1)
    gamma = P["e"] / m
    out = {}
    for tag, p in (("1", p1), ("2", p2)):
        pv = np.stack([p["px"], p["py"], p["pz"]], axis=-1)
        bdotp = (beta * pv).sum(axis=-1)
        coef = np.where(b2 > 1e-23, (gamma - 1.0) * bdotp / np.maximum(b2, 1e-23), 0.0)
        # inverse of the forward boost used in lorentz_boost_dimuon:
        #   p_lab = p* + (g-1)(b.p*)/b2 * b + g*b*E*
        # so p* = p_lab + (g-1)(b.p_lab)/b2 * b - g*b*E_lab
        ps = pv + coef[..., None] * beta - (gamma * p["e"])[..., None] * beta
        out[tag] = ps
    ps1 = out["1"]
    mod = np.maximum(np.sqrt((ps1 ** 2).sum(axis=-1)), 1e-12)
    uz = np.clip(ps1[..., 2] / mod, -1.0, 1.0)
    theta = np.arccos(uz)
    eta_cm = -np.log(np.tan(np.maximum(theta, 1e-9) / 2.0))
    phi_cm = np.arctan2(ps1[..., 1], ps1[..., 0])
    return eta_cm, phi_cm


def rebuild_at_mass(pt1, eta1, phi1, pt2, eta2, phi2, m0):
    """Rebuild an observed pair at the exact invariant mass m0.

    Preserves the pair's (pt, y, phi) and the DECAY ANGLES in the pair rest frame,
    which is the meaningful "keep the kinematics, change the mass" operation.
    It is the exact inverse of `lorentz_boost_dimuon` composed with a mass
    rescaling, so it must satisfy a round trip and rotation covariance.
    """
    mu1 = muons_from_kinematics(pt1, eta1, phi1)
    mu2 = muons_from_kinematics(pt2, eta2, phi2)
    eta_cm, phi_cm = rest_frame_directions(mu1, mu2)
    obs = pair_observables_from_muons(mu1, mu2)
    return lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"],
                                np.broadcast_to(_arr(m0), np.shape(obs["pt"])),
                                eta_cm, phi_cm)


def pair_observables_from_muons(mu1, mu2):
    """Pair (m, pt, y, phi) from two muon four-vector dicts."""
    px = np.asarray(mu1["px"]) + np.asarray(mu2["px"])
    py = np.asarray(mu1["py"]) + np.asarray(mu2["py"])
    pz = np.asarray(mu1["pz"]) + np.asarray(mu2["pz"])
    e = np.asarray(mu1["e"]) + np.asarray(mu2["e"])
    pt = np.hypot(px, py)
    r = np.clip(pz / np.maximum(e, 1e-12), -0.999999999, 0.999999999)
    m2 = np.clip(e * e - px * px - py * py - pz * pz, 0.0, None)
    return {"m": np.sqrt(m2), "pt": pt,
            "y": 0.5 * np.log((1 + r) / (1 - r)),
            "phi": np.arctan2(py, px)}

def _boost4(mu, beta, gamma):
    """Exact Lorentz boost of a four-vector dict by velocity beta.

    Forward (this function) is the inverse of _boost4 with (-beta, gamma):
        E' = g (E + b.p)
        p' = p + (g-1)(b.p)/b^2 * b + g b E
    """
    pv = np.stack([np.asarray(mu["px"]), np.asarray(mu["py"]),
                   np.asarray(mu["pz"])], axis=-1)
    e = np.asarray(mu["e"])
    b2 = (beta ** 2).sum(axis=-1)
    bdotp = (beta * pv).sum(axis=-1)
    coef = np.where(b2 > 1e-23, (gamma - 1.0) * bdotp / np.maximum(b2, 1e-23), 0.0)
    p_lab = pv + coef[..., None] * beta + (gamma * e)[..., None] * beta
    e_lab = gamma * (e + bdotp)
    return {"px": p_lab[..., 0], "py": p_lab[..., 1], "pz": p_lab[..., 2], "e": e_lab}


def rescale_mass_4vec(mu1, mu2, m0):
    """Rebuild a dimuon pair at invariant mass m0, staying in four-vector space.

    WHY THIS REPLACES THE ANGLE ROUTE
        The previous attempts extracted the rest-frame angles and fed them back
        through `lorentz_boost_dimuon`. That requires matching that function's
        angle convention exactly, and a mismatch there reproduced the original bug.
        This version never leaves four-vector space:

            1. P = mu1 + mu2,  beta = P_vec/E_P,  gamma = E_P/m_PP
            2. boost both muons into P's rest frame  (exact inverse boost)
            3. scale the rest-frame momentum to |p*| = sqrt(m0^2/4 - m_mu^2)
            4. boost back with +beta

        Steps 2 and 4 use the same routine, so a pair already at m0 is returned
        unchanged by construction -- the round trip cannot fail for algebraic
        reasons, only if the boost itself is wrong.

    The pair velocity (hence y and phi) and the rest-frame decay angles are
    preserved exactly; the pair momentum, and hence pT, scales by m0/m. Rotation
    covariance holds because everything is expressed through the pair four-vector.
    """
    p1 = {k: np.asarray(mu1[k], dtype=np.float64) for k in ("px", "py", "pz", "e")}
    p2 = {k: np.asarray(mu2[k], dtype=np.float64) for k in ("px", "py", "pz", "e")}
    P = {k: p1[k] + p2[k] for k in p1}
    Pv = np.stack([P["px"], P["py"], P["pz"]], axis=-1)
    m2 = np.maximum(P["e"] ** 2 - (Pv ** 2).sum(axis=-1), 1e-12)
    m_p = np.sqrt(m2)
    beta = Pv / np.maximum(P["e"], 1e-12)[..., None]
    gamma = P["e"] / m_p

    # step 2: into the rest frame (boost by -beta == _boost4 with beta then negate)
    r1 = _boost4(p1, -beta, gamma)
    r2 = _boost4(p2, -beta, gamma)

    def scale(r):
        pv = np.stack([r["px"], r["py"], r["pz"]], axis=-1)
        mod = np.maximum(np.sqrt((pv ** 2).sum(axis=-1)), 1e-12)
        p0 = np.sqrt(np.maximum(np.asarray(m0) ** 2 / 4.0 - M_MU ** 2, 1e-12))
        s = p0 / mod
        return {"px": r["px"] * s, "py": r["py"] * s, "pz": r["pz"] * s,
                "e": np.broadcast_to(np.asarray(m0) / 2.0, mod.shape)}

    r1 = scale(r1)
    r2 = scale(r2)
    # step 4: back to the lab
    return _boost4(r1, beta, gamma), _boost4(r2, beta, gamma)


def rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0):
    """Same as rescale_mass_4vec but starting from (pt, eta, phi) per muon."""
    mu1 = muons_from_kinematics(pt1, eta1, phi1)
    mu2 = muons_from_kinematics(pt2, eta2, phi2)
    return rescale_mass_4vec(mu1, mu2, m0)

# explicit alias: the (pt, eta, phi) entry point
rebuild_at_mass_4vec_from_kin = rebuild_at_mass_4vec

"""Pair-level encoder: x -> z with the known resonance mass as the constraint.

WHY MUON-LEVEL FAILS ON THIS DATA (measured, not argued)
--------------------------------------------------------
`code/ml/encoder.py` implements the exact Bayes posterior
    p(a | pT_reco) ∝ p(a | pT_true(a)) f_prior(pT_true(a)) / (1+a)^2
and it works, but on our data it is nearly the identity: the smoke test gives
a_mean ~ 1e-3. That is not a bug. The truth pT prior (a whole J/psi pT spectrum)
is far broader than the ~1% detector resolution, so the posterior collapses onto
the likelihood and there is nothing to shrink.

The information is elsewhere: **the pair's invariant mass is known exactly**
(PDG). For a two-body pair a known mass removes the one direction the detector
cannot measure well. So the usable encoder is pair-level:

    1. z_i^0 = reco muon i with the Bayes posterior-mean residual applied
    2. s = m0 / m(z_1^0, z_2^0)                     (exact mass projection)
    3. z_i = s * z_i^0

Step 2 is exact by construction and uses no fit to the data's peak position, so
the encoder does not inherit the data's peak shift.

Honest limit: with ONE mass constraint and two muons the correction is a single
common scale, i.e. one degree of freedom is fixed and one is left to the prior.
The per-muon differential part is not constrained by the mass and stays at the
Bayes posterior mean.
"""
from __future__ import annotations

import numpy as np

MU = 0.1056583755


def dimuon_mass(pt1, eta1, phi1, pt2, eta2, phi2):
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    pz = pt1 * np.sinh(eta1) + pt2 * np.sinh(eta2)
    # p = pT cosh(eta)  =>  p^2 = pT^2 (1 + sinh^2 eta)
    e1 = np.sqrt(pt1 * pt1 * (1.0 + np.sinh(eta1) ** 2) + MU * MU)
    e2 = np.sqrt(pt2 * pt2 * (1.0 + np.sinh(eta2) ** 2) + MU * MU)
    m2 = (e1 + e2) ** 2 - px * px - py * py - pz * pz
    return np.sqrt(np.clip(m2, 1e-8, None))


def solve_mass_scale(pt1, eta1, phi1, pt2, eta2, phi2, m0, iters: int = 12):
    """Solve m(s * p_i) = m0 for the common scale s.

    WHY NOT s = m0 / m_reco
    -----------------------
    Scaling only pT (with eta and phi fixed) scales the 3-momentum linearly, but
    the energy is E_i = sqrt(p_i^2 + m_mu^2) and the muon-mass term does NOT
    scale. So m(s) is only asymptotically linear in s. Measured on 200k synthetic
    pairs: the naive s = m0/m gives a median deviation of 2.3e-3 (consistent with
    (m_mu/E)^2) and up to 0.82 for pairs far from m0. The "exact projection" claim
    in the first version of this module was therefore wrong.

    m(s) is monotone in s, so a fixed-point iteration in log s converges to
    machine precision in a handful of steps.
    """
    s = m0 / np.clip(dimuon_mass(pt1, eta1, phi1, pt2, eta2, phi2), 1e-6, None)
    for _ in range(iters):
        m = dimuon_mass(pt1 * s, eta1, phi1, pt2 * s, eta2, phi2)
        s = s * (m0 / np.clip(m, 1e-9, None))
    return s


def encode_pairs(enc, kin: dict, m0: float, chunk: int | None = None,
                 bayes: bool = True) -> dict:
    """Encode reconstructed pairs into truth estimates.

    kin must contain pt1, eta1, phi1, q1, pt2, eta2, phi2, q2.
    Returns the corrected kinematics plus the applied correction diagnostics.
    """
    n = np.asarray(kin["pt1"]).size
    pt1 = np.asarray(kin["pt1"], np.float64)
    pt2 = np.asarray(kin["pt2"], np.float64)
    eta1 = np.asarray(kin["eta1"], np.float64)
    eta2 = np.asarray(kin["eta2"], np.float64)
    phi1 = np.asarray(kin["phi1"], np.float64)
    phi2 = np.asarray(kin["phi2"], np.float64)
    q1 = np.asarray(kin["q1"], np.float64)
    q2 = np.asarray(kin["q2"], np.float64)

    a1 = np.empty(n)
    a2 = np.empty(n)
    sd1 = np.empty(n)
    sd2 = np.empty(n)
    if chunk is None:
        chunk = 200_000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        o1 = enc.encode(pt1[s:e], eta1[s:e], q1[s:e])
        o2 = enc.encode(pt2[s:e], eta2[s:e], q2[s:e])
        a1[s:e] = o1["a_mean"]; a2[s:e] = o2["a_mean"]
        sd1[s:e] = o1["a_sd"];  sd2[s:e] = o2["a_sd"]
    if not bayes:
        # control run: no Bayes step, only the mass projection. Isolates whether
        # the posterior mean helps or hurts.
        a1[:] = 0.0
        a2[:] = 0.0
        sd1[:] = 0.0
        sd2[:] = 0.0

    m_rec = dimuon_mass(pt1, eta1, phi1, pt2, eta2, phi2)
    pt1_b = pt1 * (1.0 + a1)
    pt2_b = pt2 * (1.0 + a2)
    m_bayes = dimuon_mass(pt1_b, eta1, phi1, pt2_b, eta2, phi2)
    scale = solve_mass_scale(pt1_b, eta1, phi1, pt2_b, eta2, phi2, m0)

    return {
        "pt1": pt1_b * scale, "eta1": eta1, "phi1": phi1, "q1": q1,
        "pt2": pt2_b * scale, "eta2": eta2, "phi2": phi2, "q2": q2,
        "m_reco": m_rec, "m_after_bayes": m_bayes,
        "mass_scale": scale,
        "bayes_shift": 0.5 * (a1 + a2),
        "posterior_sd": 0.5 * (sd1 + sd2),
        "total_shift": 0.5 * ((pt1_b * scale / pt1 - 1.0) + (pt2_b * scale / pt2 - 1.0)),
    }


def summary(out: dict, m0: float) -> dict:
    m_enc = dimuon_mass(out["pt1"], out["eta1"], out["phi1"],
                        out["pt2"], out["eta2"], out["phi2"])
    return {
        "n_pairs": int(m_enc.size),
        "m_reco_median": float(np.median(out["m_reco"])),
        "m_encoded_median": float(np.median(m_enc)),
        "m_encoded_rel_to_target": float(np.median(m_enc) / m0 - 1.0),
        "mass_scale_median": float(np.median(out["mass_scale"])),
        "mass_scale_sigma_robust": float(
            0.5 * (np.percentile(out["mass_scale"], 84) - np.percentile(out["mass_scale"], 16))),
        "bayes_shift_median": float(np.median(out["bayes_shift"])),
        "posterior_sd_median": float(np.median(out["posterior_sd"])),
        "total_shift_sigma_robust": float(
            0.5 * (np.percentile(out["total_shift"], 84) - np.percentile(out["total_shift"], 16))),
    }

"""Encoder v2: a proper kinematic fit instead of a single common momentum scale.

WHAT FAILED AND WHY
-------------------
`code/ml/encoder_pair.py` corrected each pair with ONE common pT scale chosen so
that the invariant mass lands exactly on the resonance mass. Measured result: the
per-muon pT residual got WORSE, 1.575% -> 2.512% (ratio 1.594), while the mass
became exact. Diagnosis: the mass error is not a common-momentum-scale error, so a
single scale mis-attributes the angular part of the error onto pT.

WHAT THIS MODULE DOES
---------------------
A constrained least-squares fit with three correction parameters per event:

    u   common fractional pT shift      p_i -> p_i (1 + u +/- v)
    v   left/right asymmetry            (the +/- above)
    w   opening-angle correction        phi_i -> phi_i +/- w

minimising the quadratic form

    chi2(theta) = (u/su)^2 + (v/sv)^2 + (w/sw)^2   subject to   m(theta) = m0

where (su, sv, sw) are the per-event prior widths taken from the decoder's own
core scales. Linearising m about theta = 0 gives the standard closed-form solution

    theta = C g (m0 - m) / (g^T C g),    C = diag(su^2, sv^2, sw^2),  g = dm/dtheta

evaluated with a numerical gradient and iterated twice. With one constraint and
three parameters, two degrees of freedom are left to the prior -- which is the
honest statement: the mass constraint alone cannot fix both muons.

Run:  python code/ml/encoder_kinfit.py --validate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import (  # noqa: E402
    RESONANCES, kin_from_muons, lorentz_boost_dimuon,
    rebuild_at_mass_4vec,
)
from ml.encoder import BayesEncoder  # noqa: E402
from ml.encoder_pair import dimuon_mass  # noqa: E402
from ml.fastsim import FastSimulator, pair_observables  # noqa: E402

DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v5_jpspi.pt"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def mass_of(pt1, eta1, phi1, pt2, eta2, phi2):
    return dimuon_mass(pt1, eta1, phi1, pt2, eta2, phi2)


def total_scales(enc, pt, eta, q):
    """TOTAL per-dimension dispersion of the decoder at the given kinematics.

    A first version used `core_sigma`, which is only the core component of the
    scale mixture. Measured against the model's own sampling, the total is
    1.3-1.9x wider (mixture tails plus the correlation factors), so a fit using
    the core width treats a pT correction as 1.7x more expensive than it really
    is and dumps the whole mass correction into the common scale.

    Var_d = sum_k w_k [ D_{k,d}^2 * (1 + sum_{j<d} C_{dj}^2) + mu_{k,d}^2 ]
            - (sum_k w_k mu_{k,d})^2
    """
    with torch.no_grad():
        lp = torch.log(torch.as_tensor(pt, dtype=torch.float32,
                                      device=enc.device).clamp_min(1e-3))
        et = torch.as_tensor(eta, dtype=torch.float32, device=enc.device)
        qq = torch.as_tensor(q, dtype=torch.float32, device=enc.device)
        w, mu, L = enc.sim.model.params(lp, et, qq)     # (N,K), (N,K,3), (N,K,3,3)
        wk = torch.exp(w).cpu().numpy()
        muk = mu.cpu().numpy()
        Lk = L.cpu().numpy()
    n, k, d = muk.shape
    var = np.zeros((n, d))
    for kk in range(k):
        for dd in range(d):
            # row dd of L_k: variances add the squares of that whole row
            var[:, dd] += wk[:, kk] * ((Lk[:, kk, dd, :] ** 2).sum(axis=1)
                                       + muk[:, kk, dd] ** 2)
    mean = (wk[:, :, None] * muk).sum(axis=1)
    var -= mean ** 2
    sd = np.sqrt(np.clip(var, 1e-18, None))
    return sd[:, 0], sd[:, 1], sd[:, 2]


def kinfit_pass(pt1, eta1, phi1, pt2, eta2, phi2, m0, su, sv, sw, sx=None,
                iters: int = 3):
    """Four-parameter constrained fit: u (common pT scale), v (pT asymmetry),
    w (azimuthal opening), x (polar opening).

    x was added after measuring that a three-parameter fit still left the
    unweighted per-muon pT rms worse than doing nothing: the mass also depends on
    the polar opening angle, which the first version never touched.
    """
    if sx is None:
        sx = sw
    pt1 = pt1.copy(); pt2 = pt2.copy(); phi1 = phi1.copy(); phi2 = phi2.copy()
    eta1 = eta1.copy(); eta2 = eta2.copy()
    chi2 = np.zeros_like(pt1)
    for _ in range(iters):
        m = mass_of(pt1, eta1, phi1, pt2, eta2, phi2)
        r = m0 - m
        # numerical gradient of m with respect to (u, v, w)
        def m_at(u, v, w, x):
            return mass_of(pt1 * (1 + u + v), eta1 + x, wrap(phi1 + w),
                           pt2 * (1 + u - v), eta2 - x, wrap(phi2 - w))
        h = 1e-4
        g_u = (m_at(h, 0, 0, 0) - m_at(-h, 0, 0, 0)) / (2 * h)
        g_v = (m_at(0, h, 0, 0) - m_at(0, -h, 0, 0)) / (2 * h)
        g_w = (m_at(0, 0, h, 0) - m_at(0, 0, -h, 0)) / (2 * h)
        g_x = (m_at(0, 0, 0, h) - m_at(0, 0, 0, -h)) / (2 * h)
        g = np.stack([g_u, g_v, g_w, g_x], axis=1)          # (N, 4)
        C = np.stack([su ** 2, sv ** 2, sw ** 2, sx ** 2], axis=1)
        denom = np.maximum((g * g * C).sum(axis=1), 1e-12)
        k = r / denom
        du = np.clip(C[:, 0] * g[:, 0] * k, -5 * su, 5 * su)
        dv = np.clip(C[:, 1] * g[:, 1] * k, -5 * sv, 5 * sv)
        dw = np.clip(C[:, 2] * g[:, 2] * k, -5 * sw, 5 * sw)
        dx = np.clip(C[:, 3] * g[:, 3] * k, -5 * sx, 5 * sx)
        chi2 += (du / su) ** 2 + (dv / sv) ** 2 + (dw / sw) ** 2 + (dx / sx) ** 2
        pt1 = pt1 * (1 + du + dv)
        pt2 = pt2 * (1 + du - dv)
        phi1 = wrap(phi1 + dw)
        phi2 = wrap(phi2 - dw)
        eta1 = eta1 + dx
        eta2 = eta2 - dx
    return pt1, eta1, phi1, pt2, eta2, phi2, chi2


def encode_kinfit(enc, kin: dict, m0: float, chunk: int = 100_000):
    n = np.asarray(kin["pt1"]).size
    out = {k: np.empty(n) for k in ("pt1", "phi1", "pt2", "phi2", "eta1", "eta2")}
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sl = {k: np.asarray(v[s:e], np.float64) for k, v in kin.items()}
        sa1, sb1, sc1 = total_scales(enc, sl["pt1"], sl["eta1"], sl["q1"])
        sa2, sb2, sc2 = total_scales(enc, sl["pt2"], sl["eta2"], sl["q2"])
        su = 0.5 * np.hypot(sa1, sa2)
        sv = 0.5 * np.hypot(sa1, sa2)
        sw = 0.5 * np.hypot(sc1, sc2)
        sx = 0.5 * np.hypot(sb1, sb2)
        p1, e1, f1, p2, e2, f2, c2v = kinfit_pass(
            sl["pt1"], sl["eta1"], sl["phi1"], sl["pt2"], sl["eta2"],
            sl["phi2"], m0, su, sv, sw, sx)
        out["pt1"][s:e] = p1; out["phi1"][s:e] = f1; out["eta1"][s:e] = e1
        out["pt2"][s:e] = p2; out["phi2"][s:e] = f2; out["eta2"][s:e] = e2
        out.setdefault("chi2", np.zeros(n))[s:e] = c2v if False else 0.0
    out["q1"] = np.asarray(kin["q1"], np.float64)
    out["q2"] = np.asarray(kin["q2"], np.float64)
    return out


def residual_stats(pt_est, pt_true):
    r = (pt_est - pt_true) / pt_true
    return float(np.sqrt(np.mean(r * r))), float(np.mean(r))


def load_kin(m_lo, m_hi, cap):
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if not sel.any():
                continue
            for k in keys:
                acc[k].append(z[k][sel].astype(np.float64))
            tot += int(sel.sum())
        if tot >= cap:
            break
    return {k: np.concatenate(v)[:cap] for k, v in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--n", type=int, default=120_000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    reports = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        m0 = RESONANCES[region].mass
        edges = np.load(HISTS)[f"m_edges_{region}"]
        kin = load_kin(float(edges[0]), float(edges[-1]), cap=300_000)
        rng = np.random.default_rng(7)
        n = min(args.n, kin["pt1"].size)
        take = rng.choice(kin["pt1"].size, n, replace=False)
        obs = pair_observables(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                               kin["pt2"][take], kin["eta2"][take], kin["phi2"][take])
        mu1, mu2 = rebuild_at_mass_4vec(
            kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
            kin["pt2"][take], kin["eta2"][take], kin["phi2"][take], m0)
        t1, t2 = kin_from_muons(mu1), kin_from_muons(mu2)
        r = sim.dimuon(t1["pt"], t1["eta"], t1["phi"], kin["q1"][take],
                       t2["pt"], t2["eta"], t2["phi"], kin["q2"][take])
        reco = {"pt1": r["pt1"], "eta1": r["eta1"], "phi1": r["phi1"],
                "q1": kin["q1"][take],
                "pt2": r["pt2"], "eta2": r["eta2"], "phi2": r["phi2"],
                "q2": kin["q2"][take]}
        enc = BayesEncoder(str(CKPT), region=region)
        out = encode_kinfit(enc, reco, m0)
        rb = 0.5 * (residual_stats(reco["pt1"], t1["pt"])[0]
                    + residual_stats(reco["pt2"], t2["pt"])[0])
        ra = 0.5 * (residual_stats(out["pt1"], t1["pt"])[0]
                    + residual_stats(out["pt2"], t2["pt"])[0])
        bias_b = 0.5 * (residual_stats(reco["pt1"], t1["pt"])[1]
                        + residual_stats(reco["pt2"], t2["pt"])[1])
        bias_a = 0.5 * (residual_stats(out["pt1"], t1["pt"])[1]
                        + residual_stats(out["pt2"], t2["pt"])[1])
        m_enc = mass_of(out["pt1"], out["eta1"], out["phi1"],
                        out["pt2"], out["eta2"], out["phi2"])
        held = region != "jpsi"
        print(f"  {region:6s} n={n:6d} prior_muons={enc.n_prior:6d}  "
              f"rms {rb*100:5.3f}% -> {ra*100:5.3f}%  ratio {ra/rb:.3f}  "
              f"bias {bias_b*100:+.3f}% -> {bias_a*100:+.3f}%  "
              f"mass dev {np.median(m_enc)/m0-1:+.1e}  "
              f"[{'HELD OUT' if held else 'trained'}]")
        reports[region] = {
            "region": region, "held_out": held, "n_events": int(n),
            "prior_muons": int(enc.n_prior), "device": str(enc.device),
            "rms_before": rb, "rms_after": ra, "ratio": ra / rb,
            "bias_before": bias_b, "bias_after": bias_a,
            "median_mass": float(np.median(m_enc)),
            "mass_rel_dev": float(np.median(m_enc) / m0 - 1),
            "verdict": "PASS" if ra < rb else "FAIL"}
    (OUT / "encoder_kinfit.json").write_text(json.dumps(reports, indent=1),
                                             encoding="utf-8")
    npass = sum(1 for v in reports.values() if v["verdict"] == "PASS")
    print(f"  {npass}/{len(reports)} regions PASS  ->  "
          f"{OUT/'encoder_kinfit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

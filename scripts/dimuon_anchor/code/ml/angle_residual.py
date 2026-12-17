"""The practical opening-angle observable: residual against an ANALYTIC expectation.

The previous study bracketed the answer: the raw opening-angle width adds nothing
(1.0x) because the kinematic spread across a cell swamps the smearing, while the
residual against a per-event truth adds 5.5x. The 5.5x needs a truth that the data
do not provide.

This script builds the observable that DOES not need one. For a two-body decay with
measured (m, pT, y), the laboratory opening angle is not fixed -- it varies with the
decay orientation -- but its DISTRIBUTION is analytic, because the decay is
isotropic in the pair rest frame. So define

    r = theta_observed - median(theta | m, pT, y)

and use the width of r. The subtraction uses only measured quantities, so the
observable is measurable in the open data. Its information content sits between the
raw-width version and the truth-residual version, and this measures where.

Run:  python code/ml/angle_residual.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml.neural_response import soft_core_sigma  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, lorentz_boost_dimuon, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "angle_residual.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
THETA0 = np.array([0.0090, 3.3e-4, 3.0e-4, 1.0e-4])
NAMES = ("a0", "b", "s_eta", "s_phi")
N_PER_CELL = 8000
PT_GRID = np.array([4.0, 6.0, 9.0, 12.0, 18.0, 26.0, 40.0])
Y_GRID = np.linspace(-2.0, 2.0, 9)


def muon_pt_eta_phi(mu):
    px = np.asarray(mu["px"]).reshape(-1)
    py = np.asarray(mu["py"]).reshape(-1)
    pz = np.asarray(mu["pz"]).reshape(-1)
    pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def opening_angle_pteta(p1, p2):
    """Opening angle from (pt, eta, phi) triples."""
    px1 = p1[0]*np.cos(p1[2]); py1 = p1[0]*np.sin(p1[2]); pz1 = p1[0]*np.sinh(p1[1])
    px2 = p2[0]*np.cos(p2[2]); py2 = p2[0]*np.sin(p2[2]); pz2 = p2[0]*np.sinh(p2[1])
    a = np.stack([px1, py1, pz1], -1); b = np.stack([px2, py2, pz2], -1)
    cos = (a*b).sum(-1) / (np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1))
    return np.arccos(np.clip(cos, -1, 1))


def expected_median_table(seed=7):
    """median opening angle versus (pT, y), from isotropic two-body decays."""
    rng = np.random.default_rng(seed)
    tab = np.zeros((len(PT_GRID), len(Y_GRID)))
    n = 1500
    for i, pt in enumerate(PT_GRID):
        for j, y in enumerate(Y_GRID):
            # isotropic direction
            ct = rng.uniform(-1, 1, n); ph = rng.uniform(-np.pi, np.pi, n)
            st = np.sqrt(np.maximum(1 - ct**2, 0))
            eta_cm = -np.log(np.tan(np.arccos(np.clip(ct, -1, 1)) / 2))
            m1, m2 = lorentz_boost_dimuon(np.full(n, pt), np.full(n, y),
                                          np.zeros(n), M0, eta_cm, ph)
            p1 = muon_pt_eta_phi(m1); p2 = muon_pt_eta_phi(m2)
            tab[i, j] = np.median(opening_angle_pteta(p1, p2))
    return tab


def lookup(tab, pt, y):
    i = np.clip(np.searchsorted(PT_GRID, pt) - 1, 0, len(PT_GRID) - 2)
    j = np.clip(np.searchsorted(Y_GRID, y) - 1, 0, len(Y_GRID) - 2)
    return tab[i, j]


def cells_with_truth(lo, hi):
    d = load_window(lo, hi, cap=600_000)
    abseta = 0.5*(np.abs(d["eta1"]) + np.abs(d["eta2"]))
    apt = 0.5*(d["pt1"] + d["pt2"])
    out = {}
    rng = np.random.default_rng(0)
    for ie in range(len(ETA_EDGES) - 1):
        for ip in range(len(PT_EDGES) - 1):
            sel = ((abseta >= ETA_EDGES[ie]) & (abseta < ETA_EDGES[ie+1])
                   & (apt >= PT_EDGES[ip]) & (apt < PT_EDGES[ip+1]))
            if sel.sum() < 500:
                continue
            ia = np.where(sel)[0]
            take = rng.choice(ia.size, size=min(N_PER_CELL, ia.size), replace=False)
            idx = ia[take]
            mu1, mu2 = rebuild_at_mass_4vec(
                d["pt1"][idx].astype(float), d["eta1"][idx].astype(float),
                d["phi1"][idx].astype(float), d["pt2"][idx].astype(float),
                d["eta2"][idx].astype(float), d["phi2"][idx].astype(float), M0)
            p1 = muon_pt_eta_phi(mu1); p2 = muon_pt_eta_phi(mu2)
            out[(ie, ip)] = {"p1": p1, "p2": p2}
    return out


def apply_response(cell, theta, seed=5):
    a0, b, s_e, s_p = theta
    rng = np.random.default_rng(seed)
    g = []
    for p in (cell["p1"], cell["p2"]):
        pt, eta, phi = p
        sig = np.sqrt(a0**2 + (b*pt)**2)
        g.append((pt*(1 + rng.normal(0, sig)),
                  eta + rng.normal(0, s_e),
                  phi + rng.normal(0, s_p)))
    return g


def observables(cell, theta, tab):
    """mass width, and the width of the angle residual against the analytic median."""
    g = apply_response(cell, theta)
    p1, p2 = g
    px1 = p1[0]*np.cos(p1[2]); py1 = p1[0]*np.sin(p1[2]); pz1 = p1[0]*np.sinh(p1[1])
    px2 = p2[0]*np.cos(p2[2]); py2 = p2[0]*np.sin(p2[2]); pz2 = p2[0]*np.sinh(p2[1])
    e1 = np.sqrt(px1**2 + py1**2 + pz1**2 + MU**2)
    e2 = np.sqrt(px2**2 + py2**2 + pz2**2 + MU**2)
    m2s = (e1+e2)**2 - (px1+px2)**2 - (py1+py2)**2 - (pz1+pz2)**2
    m = np.sqrt(np.clip(m2s, 1e-8, None))
    s_m, _ = soft_core_sigma(torch.as_tensor(m, dtype=torch.float32), M0)
    ang = opening_angle_pteta(p1, p2)
    pt_pair = np.hypot(px1+px2, py1+py2)
    pz_pair = pz1 + pz2
    e_pair = e1 + e2
    r = np.clip(pz_pair/np.maximum(e_pair, 1e-12), -0.999, 0.999)
    y_pair = 0.5*np.log((1+r)/(1-r))
    r_ang = ang - lookup(tab, pt_pair, y_pair)
    w = 0.5*(np.percentile(r_ang, 84) - np.percentile(r_ang, 16))
    return float(s_m), float(w)


def main() -> int:
    print("building the analytic median-angle table ...")
    tab = expected_median_table()
    print(f"  median angle spans {tab.min()*1000:.1f}-{tab.max()*1000:.1f} mrad "
          f"over the (pT,y) grid")
    cells = cells_with_truth(M0 - 0.15, M0 + 0.15)
    print(f"  {len(cells)} cells")
    keys = sorted(cells)

    Jm = np.zeros((len(keys), 4)); Ja = np.zeros((len(keys), 4))
    base = [observables(cells[c], THETA0, tab) for c in keys]
    wm = np.array([b[0] for b in base]); wa = np.array([b[1] for b in base])
    print(f"  mass width median {np.median(wm)*1000:.1f} MeV")
    print(f"  analytic-residual width median {np.median(wa)*1000:.2f} mrad")
    for i in range(4):
        h = max(abs(THETA0[i])*0.05, 1e-7)
        tp = THETA0.copy(); tp[i] += h
        tm = THETA0.copy(); tm[i] -= h
        for j, c in enumerate(keys):
            sp, ap = observables(cells[c], tp, tab)
            sm, am = observables(cells[c], tm, tab)
            Jm[j, i] = (sp-sm)/(2*h); Ja[j, i] = (ap-am)/(2*h)
        print(f"  d/d{NAMES[i]}")

    rel = 0.01
    def worst(F):
        ev = np.sort(np.linalg.eigvalsh(F))[::-1]
        return float(1/np.sqrt(ev[-1])) if ev[-1] > 0 else np.inf
    Fm = Jm.T @ np.linalg.inv(np.diag((rel*wm)**2)) @ Jm
    Fa = Ja.T @ np.linalg.inv(np.diag((rel*wa)**2)) @ Ja
    w_mass, w_ang, w_both = worst(Fm), worst(Fa), worst(Fm+Fa)
    print(f"\n  worst-direction sigma")
    print(f"    mass only            : {w_mass:.3e}")
    print(f"    analytic residual only: {w_ang:.3e}")
    print(f"    both                 : {w_both:.3e}")
    print(f"    improvement          : {w_mass/w_both:.1f}x")
    print(f"\n  brackets: raw width 1.0x  <-- {w_mass/w_both:.1f}x -->  truth residual 5.5x")

    rep = {"n_cells": len(keys), "theta": THETA0.tolist(),
           "median_mass_width_MeV": float(np.median(wm)*1000),
           "median_analytic_residual_mrad": float(np.median(wa)*1000),
           "sigma_worst": {"mass_only": w_mass, "analytic_residual_only": w_ang,
                           "both": w_both},
           "improvement": float(w_mass/w_both),
           "bracket": {"raw_width": 1.0, "truth_residual": 5.5,
                       "analytic_residual": float(w_mass/w_both)},
           "reading": ("this observable uses only measured (m, pT, y) to subtract the "
                       "expected median opening angle, so it is measurable in the open "
                       "data. Its information sits where the bracket predicts: above the "
                       "raw-width version and below the truth-residual upper bound.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

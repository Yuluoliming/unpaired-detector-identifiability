"""Which additional observable breaks the worst-constrained direction?

The paper's Fisher analysis uses ONE observable, the conditional mass width, and
finds that the worst-constrained direction is 99.6% azimuthal smearing. That is a
statement about the mass, not about the data: the mass is nearly blind to sigma_phi
because a common azimuthal rotation of a back-to-back pair leaves the invariant
mass unchanged by symmetry.

This script asks the constructive question instead: what else could be measured,
and how much would it help? Two candidate observables are modelled with the same
response machinery, so their Jacobians are directly comparable:

    mass width        sigma of the reconstructed dimuon mass
    opening angle     width of the LAB opening angle between the two muons

The second is sensitive to the angular smearing for a different geometric reason,
and it is measurable in the same data: it needs only the muon directions, which
the open data release provides.

For each observable the 4x4 Fisher matrix is computed against the same 20 cells,
and the combination of the two is reported. The quantity of interest is the
1-sigma uncertainty along the worst direction before and after adding the second
observable.

Run:  python code/ml/observable_gain.py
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
from ml.fastsim import pair_observables  # noqa: E402
from ml.neural_response import soft_core_sigma  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "observable_gain.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
THETA0 = np.array([0.0090, 3.3e-4, 3.0e-4, 1.0e-4])
NAMES = ("a0", "b", "s_eta", "s_phi")
N_PER_CELL = 12000


def cells_with_truth(lo, hi):
    d = load_window(lo, hi, cap=600_000)
    abseta = 0.5 * (np.abs(d["eta1"]) + np.abs(d["eta2"]))
    apt = 0.5 * (d["pt1"] + d["pt2"])
    out = {}
    rng = np.random.default_rng(0)
    for ie in range(len(ETA_EDGES) - 1):
        for ip in range(len(PT_EDGES) - 1):
            sel = ((abseta >= ETA_EDGES[ie]) & (abseta < ETA_EDGES[ie + 1])
                   & (apt >= PT_EDGES[ip]) & (apt < PT_EDGES[ip + 1]))
            if sel.sum() < 500:
                continue
            idx_all = np.where(sel)[0]
            take = rng.choice(idx_all.size, size=min(N_PER_CELL, idx_all.size),
                              replace=False)
            idx = idx_all[take]
            mu1, mu2 = rebuild_at_mass_4vec(
                d["pt1"][idx].astype(float), d["eta1"][idx].astype(float),
                d["phi1"][idx].astype(float), d["pt2"][idx].astype(float),
                d["eta2"][idx].astype(float), d["phi2"][idx].astype(float), M0)
            # compute (pt, eta, phi) straight from the four-vectors: no
            # dict-of-arrays helper in the path, which is where the earlier
            # attempts kept going wrong
            entry = {}
            for tag, mu in (("t", mu1), ("u", mu2)):
                px = np.asarray(mu["px"]).reshape(-1)
                py = np.asarray(mu["py"]).reshape(-1)
                pz = np.asarray(mu["pz"]).reshape(-1)
                pt = np.hypot(px, py)
                entry[f"{tag}pt"] = pt
                entry[f"{tag}eta"] = np.arcsinh(pz / np.maximum(pt, 1e-12))
                entry[f"{tag}phi"] = np.arctan2(py, px)
            out[(ie, ip)] = entry
    return out, len(out)


def apply_response(truth, theta, seed=5):
    a0, b, s_e, s_p = theta
    rng = np.random.default_rng(seed)
    g = []
    for tag in ("t", "u"):
        pt, eta, phi = truth[f"{tag}pt"], truth[f"{tag}eta"], truth[f"{tag}phi"]
        sig = np.sqrt(a0 ** 2 + (b * pt) ** 2)
        g.append({"pt": pt * (1 + rng.normal(0, sig)),
                  "eta": eta + rng.normal(0, s_e),
                  "phi": phi + rng.normal(0, s_p)})
    return g


def opening_angle(g):
    """Laboratory opening angle between the two muons."""
    m1, m2 = g
    px1 = m1["pt"] * np.cos(m1["phi"]); py1 = m1["pt"] * np.sin(m1["phi"])
    pz1 = m1["pt"] * np.sinh(m1["eta"])
    px2 = m2["pt"] * np.cos(m2["phi"]); py2 = m2["pt"] * np.sin(m2["phi"])
    pz2 = m2["pt"] * np.sinh(m2["eta"])
    p1 = np.stack([px1, py1, pz1], -1); p2 = np.stack([px2, py2, pz2], -1)
    cos = (p1 * p2).sum(-1) / (np.linalg.norm(p1, axis=-1) * np.linalg.norm(p2, axis=-1))
    return np.arccos(np.clip(cos, -1, 1))


def mass_of(g):
    m1, m2 = g
    px1 = m1["pt"] * np.cos(m1["phi"]); py1 = m1["pt"] * np.sin(m1["phi"])
    pz1 = m1["pt"] * np.sinh(m1["eta"])
    px2 = m2["pt"] * np.cos(m2["phi"]); py2 = m2["pt"] * np.sin(m2["phi"])
    pz2 = m2["pt"] * np.sinh(m2["eta"])
    e1 = np.sqrt(px1**2 + py1**2 + pz1**2 + MU**2)
    e2 = np.sqrt(px2**2 + py2**2 + pz2**2 + MU**2)
    m2s = (e1 + e2)**2 - (px1 + px2)**2 - (py1 + py2)**2 - (pz1 + pz2)**2
    return np.sqrt(np.clip(m2s, 1e-8, None))


def pair_from_truth(truth):
    """The truth dict is (tpt,teta,tphi,upt,ueta,uphi); convert to two muon dicts."""
    return ({"pt": truth["tpt"], "eta": truth["teta"], "phi": truth["tphi"]},
            {"pt": truth["upt"], "eta": truth["ueta"], "phi": truth["uphi"]})


def observables(g, truth=None):
    """Mass width, and the opening-angle RESIDUAL width.

    The raw opening-angle width across a cell is dominated by the spread of the
    pairs' own kinematics, not by the smearing. The residual against the unsmeared
    truth of the SAME event removes that spread, which is the observable that
    should be sensitive to the angular resolution.
    """
    s_m, _ = soft_core_sigma(torch.as_tensor(mass_of(g), dtype=torch.float32), M0)
    ang = opening_angle(g)
    if truth is None:
        w_ang = 0.5 * (np.percentile(ang, 84) - np.percentile(ang, 16))
    else:
        d = ang - opening_angle(pair_from_truth(truth))
        w_ang = 0.5 * (np.percentile(d, 84) - np.percentile(d, 16))
    return float(s_m), float(w_ang)


def jacobian(truths, theta):
    cells = sorted(truths)
    Jm = np.zeros((len(cells), 4)); Ja = np.zeros((len(cells), 4))
    unsmeared = [{k: truths[c][k].copy() for k in truths[c]}
                 for c in cells]
    base = [observables(apply_response(truths[c], theta), unsmeared[j])
            for j, c in enumerate(cells)]
    wm = np.array([b[0] for b in base]); wa = np.array([b[1] for b in base])
    for i in range(4):
        h = max(abs(theta[i]) * 0.05, 1e-7)
        tp = theta.copy(); tp[i] += h
        tm = theta.copy(); tm[i] -= h
        for j, c in enumerate(cells):
            sp, ap = observables(apply_response(truths[c], tp), unsmeared[j])
            sm, am = observables(apply_response(truths[c], tm), unsmeared[j])
            Jm[j, i] = (sp - sm) / (2 * h)
            Ja[j, i] = (ap - am) / (2 * h)
        print(f"  d/d{NAMES[i]:6s} done")
    return Jm, Ja, wm, wa


def fisher_parts(J, w, rel):
    C = np.diag((rel * w) ** 2)
    return J.T @ np.linalg.inv(C) @ J


def worst(F):
    ev = np.linalg.eigvalsh(F)
    ev = np.sort(ev)[::-1]
    if ev[-1] <= 0:
        return np.inf
    return float(1.0 / np.sqrt(ev[-1]))


def main() -> int:
    print("building truth per cell ...")
    truths, ncells = cells_with_truth(M0 - 0.15, M0 + 0.15)
    print(f"  {ncells} cells")
    print("computing the Jacobian for both observables ...")
    Jm, Ja, wm, wa = jacobian(truths, THETA0)
    print(f"\n  mass width      : median {np.median(wm)*1000:.1f} MeV")
    print(f"  opening angle   : median {np.median(wa)*1000:.1f} mrad")
    print(f"  |d angle / d s_phi| median: {np.median(np.abs(Ja[:,3]))*1000:.2f} mrad per unit")

    rel = 0.01
    Fm = fisher_parts(Jm, wm, rel)
    Fa = fisher_parts(Ja, wa, rel)
    w_mass = worst(Fm); w_ang = worst(Fa); w_both = worst(Fm + Fa)
    print(f"\n  worst-direction sigma")
    print(f"    mass only        : {w_mass:.3e}")
    print(f"    opening angle only: {w_ang:.3e}")
    print(f"    both             : {w_both:.3e}")
    print(f"    improvement from adding the angle: {w_mass / w_both:.1f}x")

    rep = {"n_cells": int(ncells), "theta_truth": THETA0.tolist(),
           "params": list(NAMES),
           "median_mass_width_MeV": float(np.median(wm) * 1000),
           "median_angle_width_mrad": float(np.median(wa) * 1000),
           "sigma_worst": {"mass_only": w_mass, "angle_only": w_ang, "both": w_both},
           "improvement_factor": float(w_mass / w_both),
           "reading": ("the opening angle is sensitive to s_phi for a geometric reason the "
                       "mass is not: it measures the muon directions directly. If adding it "
                       "shrinks the worst direction substantially, it is the observable that "
                       "should be added, and it is measurable in the same open data.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

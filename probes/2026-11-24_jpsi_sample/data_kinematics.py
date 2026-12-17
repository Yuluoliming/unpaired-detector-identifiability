# -*- coding: utf-8 -*-
"""Probe (not a formal run; numbers are not quotable).

Where do the J/psi signal pairs of the data sit in pair pT, pair rapidity and decay angle, and where do the
rows of the present generator pool sit?  Used only to choose the generation range of a new sample.

Data: D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1 (read only).  Selection and signal definition are those of
_audit/FND5p/fnd5p.py: both muons pT > 3.5, |eta| < 2.4, the twelve onia cells, exactly two muons in the event,
signal = counts in [2.95, 3.25) minus the straight line through the sidebands [2.70, 2.90) and [3.30, 3.50),
which is 0.75 * (N_left + N_right).

Known answers: (a) the decay angle of a synthetic decay is recovered; (b) the signal per cell equals
_audit/FND5p/S3_jpsi.json -> central.<cell>.N2.sig.
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
sys.path.insert(0, os.path.join(ROOT, "src"))
from otus_fastsim.anchors import cells as grid  # noqa: E402

PAIRS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")
POOL = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\priors", "biased_v1", "jpsi_fsr_biased_v1.npz")
S3 = os.path.join(ROOT, "_audit", "FND5p", "S3_jpsi.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_kinematics.json")
ONIA = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
M_MU = 0.1056583755
JLO, JW, JNB = 2.60, 0.0005, 1900

E_PT = np.array([0, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 30, 35, 40, 50, 60, 80, 1e4], dtype=np.float64)
E_Y = np.array([0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 10], dtype=np.float64)
E_C = np.linspace(-1.0, 1.0, 11)
E_PBAR = np.array([5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40], dtype=np.float64)
E_MU = np.array([3.5, 4, 5, 6, 8, 10, 12, 15, 20, 30, 1e4], dtype=np.float64)


def four(pt, eta, phi):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return np.stack([np.sqrt(px * px + py * py + pz * pz + M_MU * M_MU), px, py, pz])


def kin(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2):
    """Pair pT, pair rapidity, cosine of the helicity-frame angle of the positive muon."""
    a, b = four(pt1, eta1, phi1), four(pt2, eta2, phi2)
    p = a + b
    m2 = np.clip(p[0] ** 2 - p[1] ** 2 - p[2] ** 2 - p[3] ** 2, 1e-12, None)
    m = np.sqrt(m2)
    ptp = np.hypot(p[1], p[2])
    y = 0.5 * np.log((p[0] + p[3]) / (p[0] - p[3]))
    pos = np.where(q1 > 0, 1.0, 0.0)
    mu = a * pos + b * (1.0 - pos)                       # the positive muon
    pmag = np.sqrt(p[1] ** 2 + p[2] ** 2 + p[3] ** 2)
    n = p[1:] / np.clip(pmag, 1e-12, None)               # direction of the pair in the laboratory
    pl = mu[1] * n[0] + mu[2] * n[1] + mu[3] * n[2]      # muon momentum along it
    gam, bg = p[0] / m, pmag / m
    pl_star = gam * pl - bg * mu[0]                      # boosted along the pair direction
    e_star = gam * mu[0] - bg * pl
    pstar = np.sqrt(np.clip(e_star ** 2 - M_MU ** 2, 1e-18, None))
    return ptp, y, pl_star / pstar, m


def self_test():
    rng = np.random.default_rng(73700001)
    n = 20000
    mj = 3.0969
    c = rng.uniform(-1, 1, n)
    ph = rng.uniform(-np.pi, np.pi, n)
    ptj, yj, phj = rng.uniform(0.5, 60, n), rng.uniform(-2, 2, n), rng.uniform(-np.pi, np.pi, n)
    mt = np.hypot(mj, ptj)
    P = np.stack([mt * np.cosh(yj), ptj * np.cos(phj), ptj * np.sin(phj), mt * np.sinh(yj)])
    pm = np.sqrt(P[1] ** 2 + P[2] ** 2 + P[3] ** 2)
    z = P[1:] / pm
    ref = np.array([0.0, 0.0, 1.0])[:, None] * np.ones(n)
    x = np.cross(ref.T, z.T).T
    x /= np.linalg.norm(x, axis=0)
    yv = np.cross(z.T, x.T).T
    ps = np.sqrt(mj * mj / 4 - M_MU ** 2)
    s = np.sqrt(1 - c * c)
    d = ps * (c * z + s * np.cos(ph) * x + s * np.sin(ph) * yv)     # positive muon in the rest frame
    out = []
    for sign in (+1.0, -1.0):
        k = sign * d
        e = np.full(n, mj / 2)
        kl = k[0] * z[0] + k[1] * z[1] + k[2] * z[2]
        gam, bg = P[0] / mj, pm / mj
        kl_lab = gam * kl + bg * e
        lab = k + (kl_lab - kl) * z
        pt = np.hypot(lab[0], lab[1])
        out.append((pt, np.arcsinh(lab[2] / pt), np.arctan2(lab[1], lab[0])))
    q1 = np.where(rng.uniform(size=n) < 0.5, 1, -1)                 # the positive muon is first or second
    first = [np.where(q1 > 0, out[0][i], out[1][i]) for i in range(3)]
    second = [np.where(q1 > 0, out[1][i], out[0][i]) for i in range(3)]
    ptp, y, cc, m = kin(*first, q1, *second, -q1)
    res = {"cos": float(np.max(np.abs(cc - c))), "pt": float(np.max(np.abs(ptp - ptj))),
           "y": float(np.max(np.abs(y - yj))), "m": float(np.max(np.abs(m - mj)))}
    res["pass"] = bool(max(res.values()) < 1e-8)
    return res


def hists(ptp, y, c, pbar, pt1, pt2, w):
    h = lambda v, e: np.histogram(v, bins=e, weights=w)[0]
    return {"pt": h(ptp, E_PT), "absy": h(np.abs(y), E_Y), "cos": h(c, E_C), "pbar": h(pbar, E_PBAR),
            "mu_hi": h(np.maximum(pt1, pt2), E_MU), "mu_lo": h(np.minimum(pt1, pt2), E_MU),
            "pt_absy": np.histogram2d(ptp, np.abs(y), bins=[E_PT, E_Y], weights=w)[0],
            "pt_cos": np.histogram2d(ptp, c, bins=[E_PT, E_C], weights=w)[0]}


def data():
    acc, cell_sig = None, {c: 0.0 for c in ONIA}
    i = lambda a: int(round((a - JLO) / JW))
    for p in sorted(glob.glob(os.path.join(PAIRS, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            bj = np.floor((m - JLO) / JW).astype(np.int64)
            pre = (bj >= 0) & (bj < JNB) & (np.asarray(d["nMuon"]) == 2)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
            bj = bj[pre]
        a = grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
        cell = np.asarray(a["cell"], dtype=np.int64)
        w = np.where((bj >= i(2.95)) & (bj < i(3.25)), 1.0, 0.0)
        w = np.where(((bj >= i(2.70)) & (bj < i(2.90))) | ((bj >= i(3.30)) & (bj < i(3.50))), -0.75, w)
        ok = np.isin(cell, ONIA) & (w != 0.0)
        v = {k: x[ok] for k, x in v.items()}
        w, cell, pbar = w[ok], cell[ok], np.asarray(a["pbar_t"], dtype=np.float64)[ok]
        for c in ONIA:
            cell_sig[c] += float(w[cell == c].sum())
        ptp, y, cc, _ = kin(v["pt1"], v["eta1"], v["phi1"], v["q1"], v["pt2"], v["eta2"], v["phi2"], v["q2"])
        h = hists(ptp, y, cc, pbar, v["pt1"], v["pt2"], w)
        acc = h if acc is None else {k: acc[k] + h[k] for k in h}
    return acc, cell_sig


def pool():
    z = np.load(POOL)
    v = {k: np.asarray(z[k], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "weight", "m")}
    a = grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
    cell = np.asarray(a["cell"], dtype=np.int64)
    ok = np.isin(cell, ONIA)
    v = {k: x[ok] for k, x in v.items()}
    pbar = np.asarray(a["pbar_t"], dtype=np.float64)[ok]
    ptp, y, cc, _ = kin(v["pt1"], v["eta1"], v["phi1"], v["q1"], v["pt2"], v["eta2"], v["phi2"], v["q2"])
    return (hists(ptp, y, cc, pbar, v["pt1"], v["pt2"], v["weight"]),
            hists(ptp, y, cc, pbar, v["pt1"], v["pt2"], np.ones_like(ptp)), int(ok.sum()))


def main():
    st = self_test()
    print("self test:", st)
    if not st["pass"]:
        raise SystemExit("self test failed")
    hd, cell_sig = data()
    ref = json.load(open(S3, encoding="utf-8"))["central"]
    dmax = max(abs(cell_sig[c] - float(ref[str(c)]["N2"]["sig"])) for c in ONIA)
    tot = sum(cell_sig.values())
    print("known answer: signal per cell against S3_jpsi.json, largest difference %.3g; total %.1f" % (dmax, tot))
    if dmax > 1e-6:
        raise SystemExit("known answer failed")
    hw, hr, nrow = pool()
    out = {"self_test": st, "known_answer_max_diff": dmax, "data_signal_total": tot, "pool_rows_in_cells": nrow,
           "edges": {"pt": E_PT.tolist(), "absy": E_Y.tolist(), "cos": E_C.tolist(), "pbar": E_PBAR.tolist(), "mu": E_MU.tolist()},
           "data": {k: v.tolist() for k, v in hd.items()},
           "pool_weighted": {k: v.tolist() for k, v in hw.items()},
           "pool_rows": {k: v.tolist() for k, v in hr.items()}}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)

    def table(key, edges, name):
        d, w, r = hd[key], hw[key], hr[key]
        print("\n%s: share of data signal / of pool by weight / of pool by rows (pool rows)" % name)
        for k in range(len(d)):
            print("  [%6g, %6g)  %6.2f%%  %6.2f%%  %6.2f%%  (%d)" % (edges[k], edges[k + 1], 100 * d[k] / d.sum(),
                                                                    100 * w[k] / w.sum(), 100 * r[k] / r.sum(), r[k]))
    table("pt", E_PT, "pair pT")
    table("absy", E_Y, "|pair rapidity|")
    table("cos", E_C, "cos(helicity angle of the positive muon)")
    table("mu_hi", E_MU, "pT of the harder muon")
    table("mu_lo", E_MU, "pT of the softer muon")
    table("pbar", E_PBAR, "mean pT of the two muons")
    c = np.cumsum(hd["pt"]) / hd["pt"].sum()
    print("\ncumulative share of data signal below each pair-pT edge:")
    print("  " + "  ".join("%g:%.4f" % (E_PT[k + 1], c[k]) for k in range(len(c))))


if __name__ == "__main__":
    main()

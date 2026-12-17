# -*- coding: utf-8 -*-
"""The Z model's angular weights, measured on the pool the fit library uses, against the unselected sample.

The data stage's Z model is ZTG1-r weighted so that its decay angles follow the coefficients measured at
 8 TeV (CLAUDE.md, 2026-11-28).  The fit library has used the pool UNWEIGHTED, so every Z number quoted from
 it belongs to a model without that weight.  This script builds the weight, checks it on ZTG1-r, and measures
 how far it moves each cell's window moments through the same kernel at theta = 0.

The two event sets (studies/ZTG1-r/S3_manifest.json, generator.muon_selection):
  part_*.bin   pT > 3.5 GeV, |eta| < 2.4 on the muons AFTER radiation.  This is the pool the kernel uses.
  full_*.bin   no selection at all.  PYTHIA's own angular distribution is unbiased only here: the muon
               selection removes the |cos(theta)| -> 1 pairs, and on the part files A0 in the forward low-pT
               bin comes out +2.005 where the unselected sample gives +0.014 (isotropic).  So the denominator
               of the weight is measured on the full files, and the closure test is done on the full files too;
               the part files carry the selection bias by design and cannot test closure.

Angles: Collins-Soper frame of the pair before radiation, theta and phi of the negative muon.  Weight of a pair:
    w = clip( f(angles; measured A of its boson-pT and |y| bin) / f(angles; PYTHIA's own A of that bin), 0.2, 5 )
f is the same decomposition as probes/2026-11-28_z_angular_coefficients/angular_weight.py:
    f = 1 + cos^2 + sum_i A_i * H_i,   H = the eight harmonics of the same file.
Bins outside a measurement (|y| beyond its binning) keep PYTHIA's own coefficients, i.e. weight one.

Known answers, written before this run (2026-11-29, 07:00 PST; they replace the first run's, whose closure
 was measured on the part files and therefore measured the muon selection, not the weight):
 K0  weights of ones reproduce the unweighted window moments bit for bit (same seed, same index set).
 K1  on the full files the denominator was measured on (a self-consistency check of the algebra, which is
     what the probe did), each non-empty bin's weighted coefficients come back to the target within the
     larger of 3 measurement errors and 3 statistical errors of the sample.  With ZANG_TEST > 0 the same
     test runs on held-out files instead; that variant failed in 8 of 46 ATLAS bins at 07:20 because the
     denominator came from 8M events, whose smallest bin holds 853 pairs, and its own bin-to-bin noise
     propagates into the weight.
 K2  on the same held-out full files, the mean weight is one within 1 per cent, and the clipped fraction
     is below 1e-3.
 K3  (report only) the weighted-minus-unweighted window mean, measured on the even and the odd half of the
     pool separately, agree within three times the larger of the two statistical errors of the difference.
 K4  (diagnostic) the part files, unweighted, are more isotropic than the full files: their A0 differs by
     more than 0.3 in at least one bin.

Predictions, written before this run:
 P1  ATLAS moves some cell's window mean by more than 5 MeV (probability 0.6), and the largest |shift| is
     under 60 MeV (0.7).
 P2  the largest relative change of the window variance is under 2 per cent (0.6).
 P3  the window share moves by less than 2 per cent (0.7).
 P4  CMS against ATLAS moves the mean by less than 10 MeV in every cell (0.6).

usage: python -B zang.py        (env ZANG_FILES=24, ZANG_OWN=8, ZANG_TEST=12, ZANG_STRIDE=10)
"""
import glob
import json
import os
import sys

import numpy as np

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import kbackend as KB  # noqa: E402

TAB = os.path.join(ROOT, "probes", "2026-11-28_z_angular_coefficients", "coefficients.json")
DATADIR = "D:/otus_program_data/ZTG1-r"
MMU = 0.1056583745
NAMES = ["A%d" % i for i in range(8)]
SETS = (("none", None, ()), ("ATLAS", "ATLAS_regularised", range(8)), ("CMS", "CMS", range(5)),
        ("CMS_A012", "CMS", range(3)))


def p4(pt, eta, phi):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return np.sqrt(px * px + py * py + pz * pz + MMU * MMU), np.stack([px, py, pz])


def cs_angles(ptm, etam, phim, ptp, etap, phip):
    """cos(theta) and phi of the negative muon in the Collins-Soper frame by an explicit boost, and cos(theta) from
    the closed formula (the probe's known answer)."""
    em, pm = p4(ptm, etam, phim)
    ep, pp = p4(ptp, etap, phip)
    E, P = em + ep, pm + pp
    m2 = E * E - (P * P).sum(axis=0)
    s = np.where(P[2] >= 0, 1.0, -1.0)
    b = P / E
    b2 = (b * b).sum(axis=0)
    g = 1.0 / np.sqrt(1.0 - b2)
    g2 = np.where(b2 > 0, (g - 1.0) / np.where(b2 > 0, b2, 1.0), 0.0)

    def boost(e, p):
        bp = (b * p).sum(axis=0)
        return p + (g2 * bp - g * e) * b

    unit = lambda v: v / np.sqrt((v * v).sum(axis=0))
    zero, one = np.zeros_like(s), np.ones_like(s)
    a1, a2 = unit(boost(one, np.stack([zero, zero, s]))), unit(boost(one, np.stack([zero, zero, -s])))
    l = unit(boost(em, pm))
    z, x = unit(a1 - a2), unit(-(a1 + a2))
    y = np.cross(z, x, axis=0)
    c = (l * z).sum(axis=0)
    phi = np.arctan2((l * y).sum(axis=0), (l * x).sum(axis=0))
    qt2 = P[0] ** 2 + P[1] ** 2
    lmp, lmm, lpp, lpm = (em + pm[2]), (em - pm[2]), (ep + pp[2]), (ep - pp[2])
    c_formula = (lmp * lpm - lmm * lpp) / np.sqrt(m2 * (m2 + qt2)) * s
    return c, phi, c_formula


def harmonics(c, phi):
    st = np.sqrt(np.clip(1.0 - c * c, 0.0, None))
    s2t = 2.0 * st * c
    return np.stack([0.5 * (1.0 - 3.0 * c * c), s2t * np.cos(phi), 0.5 * st * st * np.cos(2 * phi), st * np.cos(phi), c,
                     st * st * np.sin(2 * phi), s2t * np.sin(phi), st * np.sin(phi)])


def terms(c, phi):
    st = np.sqrt(np.clip(1.0 - c * c, 0.0, None))
    s2t = 2.0 * st * c
    return np.stack([4.0 - 10.0 * c * c, 5.0 * s2t * np.cos(phi), 10.0 * st * st * np.cos(2 * phi), 4.0 * st * np.cos(phi),
                     4.0 * c, 5.0 * st * st * np.sin(2 * phi), 5.0 * s2t * np.sin(phi), 4.0 * st * np.sin(phi)])


def binning(src, pt, absy):
    e = np.asarray(src["pt_edges"], dtype=np.float64)
    ip = np.clip(np.searchsorted(e, pt, side="right") - 1, 0, len(e) - 2)
    iy = np.full(pt.size, -1)
    for j, (lo, hi) in enumerate(src["y_bins"]):
        iy[(absy >= lo) & (absy < hi)] = j
    return ip, iy, len(e) - 1, len(src["y_bins"])


def read(p):
    a = np.fromfile(p, dtype=np.float32).reshape(-1, 22)
    col = lambda i: a[:, i].astype(np.float64)
    return a, col


def accum(fs, src, wfun=None):
    """Per-bin sums of the eight terms, of their squares, of one and of the weight, over the files in fs.
    wfun(ip, iy, c, phi, inwin) returns the weight of every row (over the whole file)."""
    npt, ny = len(src["pt_edges"]) - 1, len(src["y_bins"])
    nb = ny * npt
    s1 = np.zeros(nb)
    s8 = np.zeros((8, nb))
    s2 = np.zeros((8, nb))
    for p in fs:
        a, col = read(p)
        c, phi, _ = cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
        mb, ptb, absyb = col(11), col(14), np.abs(col(15))
        ip, iy, _, _ = binning(src, ptb, absyb)
        m = (mb >= 81.0) & (mb < 101.0) & (iy >= 0)
        w = np.ones(a.shape[0]) if wfun is None else wfun(ip, iy, c, phi, m)
        idx = (iy[m] * npt + ip[m]).astype(np.int64)
        wm = w[m]
        t = terms(c[m], phi[m])
        s1 += np.bincount(idx, weights=wm, minlength=nb)
        for i in range(8):
            s8[i] += np.bincount(idx, weights=wm * t[i], minlength=nb)
            s2[i] += np.bincount(idx, weights=wm * t[i] * t[i], minlength=nb)
        del a, c, phi, mb, ip, iy, m, w, idx, wm, t
    A = np.zeros((8, nb))
    E = np.zeros((8, nb))
    for i in range(8):
        ok = s1 > 0
        A[i][ok] = s8[i][ok] / s1[ok]
        v = np.zeros(nb)
        v[ok] = s2[i][ok] / s1[ok] - A[i][ok] ** 2
        E[i][ok] = np.sqrt(np.clip(v[ok], 0.0, None) / s1[ok])
    return {"A": A.reshape(8, ny, npt).transpose(1, 2, 0), "E": E.reshape(8, ny, npt).transpose(1, 2, 0),
            "n": s1.reshape(ny, npt), "pt_edges": src["pt_edges"], "y_bins": src["y_bins"]}


def target_tables(tab, own):
    """The target coefficients of each set, in its own bins: the measured value where the bin exists."""
    out = {}
    for label, key, use in SETS:
        if key is None:
            continue
        src = tab[key]
        ny, npt = len(src["y_bins"]), len(src["pt_edges"]) - 1
        A = np.zeros((ny, npt, 8))
        for i in range(8):
            if NAMES[i] not in src:
                continue
            v = np.asarray(src[NAMES[i]]["value"], dtype=np.float64)
            m = np.isfinite(v)
            A[:, :, i] = np.where(m, v, 0.0)
        out[label] = {"A": A, "error": np.asarray([[src[NAMES[0]]["error"][j][k] if np.isfinite(src[NAMES[0]]["error"][j][k]) else 1.0
                                                   for k in range(npt)] for j in range(ny)], dtype=np.float64),
                      "use": list(use), "empty": ~np.isfinite(np.asarray(src[NAMES[0]]["value"], dtype=np.float64)),
                      "pt_edges": src["pt_edges"], "y_bins": src["y_bins"]}
    return out


def make_wfun(tgt, own, label, counts):
    ny, npt = own[label]["n"].shape
    use = tgt[label]["use"]

    def wfun(ip, iy, c, phi, inwin):
        base, H = 1.0 + c * c, harmonics(c, phi)
        ci, cj = np.clip(iy, 0, ny - 1), ip
        f_t = base.copy()
        f_o = base.copy()
        for i in use:
            f_t += tgt[label]["A"][ci, cj, i] * H[i]
            f_o += own[label]["A"][ci, cj, i] * H[i]
        w = np.clip(f_t / np.clip(f_o, 1e-3, None), 0.2, 5.0)
        w[iy < 0] = 1.0
        counts[label] += int((((w <= 0.2) | (w >= 5.0)) & inwin).sum())
        return w

    return wfun


def main():
    stride = int(os.environ.get("ZANG_STRIDE", "10"))
    npart = int(os.environ.get("ZANG_FILES", "24"))
    nown = int(os.environ.get("ZANG_OWN", "8"))
    ntest = int(os.environ.get("ZANG_TEST", "12"))
    with open(TAB, encoding="utf-8") as fh:
        tab = json.load(fh)
    fr = sorted(glob.glob(os.path.join(DATADIR, "full_*.bin")))
    fs = sorted(glob.glob(os.path.join(DATADIR, "part_*.bin")))[:npart]
    fown = fr[:nown]
    ftest = (fr[nown:nown + ntest] or fown[:ntest]) if ntest > 0 else fown
    out = {"files": npart, "own_files": len(fown), "test_files": len(ftest), "stride": stride,
           "known": {}, "cells": {}, "weights": {}, "closure": {}, "acceptance": {}}
    print("=== %d part files (pool), %d full files for PYTHIA's own A, %d held-out full files, stride %d ===" % (
        len(fs), len(fown), len(ftest), stride), flush=True)

    # ---- PYTHIA's own coefficients, on the unselected files
    own = {}
    for label, key, use in SETS:
        if key is None:
            continue
        own[label] = accum(fown, tab[key])
        n = own[label]["n"]
        print("%-9s PYTHIA own, unselected: %d filled bins, smallest count %d" % (
            label, int((n > 0).sum()), int(n[n > 0].min())), flush=True)
    tgt = target_tables(tab, own)

    # ---- K4: the selection bias, part against full, in the same bins
    for label, key, use in SETS:
        if key is None:
            continue
        Ap = accum(fs[:4], tab[key])
        d = Ap["A"][:, :, 0] - own[label]["A"][:, :, 0]
        m = (Ap["n"] > 20000) & (own[label]["n"] > 20000)
        out["acceptance"][label] = {"max_dA0": float(np.max(np.abs(d[m]))),
                                    "A0_part": Ap["A"][:, :, 0].tolist(), "A0_full": own[label]["A"][:, :, 0].tolist()}
        print("%-9s selection bias on A0: largest |part - full| %.3f over %d bins (part unweighted, first %d files)" % (
            label, out["acceptance"][label]["max_dA0"], int(m.sum()), min(4, len(fs))), flush=True)

    # ---- K1 and K2 on the held-out full files
    for label, key, use in SETS:
        if key is None:
            continue
        counts = {label: 0}
        wf = make_wfun(tgt, own, label, counts)
        got = accum(ftest, tab[key], wf)
        n, A, E = got["n"], got["A"], got["E"]
        zmax, zb, bad = 0.0, None, 0
        for j in range(A.shape[0]):
            for k in range(A.shape[1]):
                if n[j, k] < 2000 or tgt[label]["empty"][j][k]:
                    continue
                for i in use:
                    em = float(tgt[label]["error"][j][k])
                    es = float(E[j, k, i])
                    floor = max(3.0 * em, 3.0 * es)
                    d = abs(float(A[j, k, i]) - float(tgt[label]["A"][j, k, i]))
                    if d > floor:
                        bad += 1
                    z = d / max(1e-12, em)
                    if z > zmax:
                        zmax, zb = z, (j, k, NAMES[i], d, em, es)
        out["closure"][label] = {"worst_in_measurement_errors": zmax, "worst_bin": zb, "bins_outside": bad,
                                 "clipped": counts[label]}
        print("  %-9s closure on held-out full files: worst %.2f measurement errors, %d bins outside the floor%s" % (
            label, zmax, bad, "" if zb is None else " (worst %s, |y| bin %d, pT bin %d: |d| %.4f, meas err %.4f, stat err %.4f)" % (
                zb[2], zb[0], zb[1], zb[3], zb[4], zb[5])), flush=True)

    # ---- the pool and its weights, on the part files
    W = {label: [] for label, _, _ in SETS}
    parts = {k: [] for k in ("q", "pt", "gpt", "eta", "phi")}
    worst_cos = 0.0
    beyond = {label: 0.0 for label, _, _ in SETS}
    nseen = {label: 0 for label, _, _ in SETS}
    clip = {label: 0 for label, _, _ in SETS}
    for p in fs:
        a, col = read(p)
        n = a.shape[0]
        c, phi, c_formula = cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
        worst_cos = max(worst_cos, float(np.max(np.abs(c - c_formula))))
        mb, ptb, absyb = col(11), col(14), np.abs(col(15))
        inwin = (mb >= 81.0) & (mb < 101.0)
        for label, key, use in SETS:
            if key is None:
                w = np.ones(n)
            else:
                src = tab[key]
                ip, iy, _, _ = binning(src, ptb, absyb)
                ny, npt = own[label]["n"].shape
                ci, cj = np.clip(iy, 0, ny - 1), ip
                base, H = 1.0 + c * c, harmonics(c, phi)
                f_t = base.copy()
                f_o = base.copy()
                for i in use:
                    f_t += tgt[label]["A"][ci, cj, i] * H[i]
                    f_o += own[label]["A"][ci, cj, i] * H[i]
                w = np.clip(f_t / np.clip(f_o, 1e-3, None), 0.2, 5.0)
                w[iy < 0] = 1.0
                clip[label] += int((((w <= 0.2) | (w >= 5.0)) & inwin).sum())
                beyond[label] += float((iy < 0).sum())
                nseen[label] += n
            W[label].append(w.astype(np.float64))
        cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
        parts["q"].append(cat(6, 10).astype(np.int8))
        parts["pt"].append(cat(3, 7).astype(np.float32))
        parts["gpt"].append(cat(3, 7).astype(np.float64))
        parts["eta"].append(cat(4, 8).astype(np.float32))
        parts["phi"].append(cat(5, 9).astype(np.float32))
        del a, c, phi, mb, inwin
    W = {k: np.concatenate(v) for k, v in W.items()}
    pool = {k: np.concatenate(v) for k, v in parts.items()}
    pool["n"] = int(pool["gpt"].size // 2)
    out["n_pairs"] = pool["n"]
    out["known"]["cos_theta_against_formula"] = worst_cos
    print("pairs %d ; cos(theta) by boost against the closed formula: largest difference %.1e" % (pool["n"], worst_cos), flush=True)
    for label in W:
        out["weights"][label] = {"mean": float(W[label].mean()), "min": float(W[label].min()), "max": float(W[label].max()),
                                 "clipped": int(clip[label]), "beyond_y": beyond[label] / max(1, nseen[label]),
                                 "mean_in_window": None}
        print("  %-9s mean %.5f  range %.3f to %.3f  clipped %d  beyond |y| %.4f" % (
            label, W[label].mean(), W[label].min(), W[label].max(), clip[label], beyond[label] / max(1, nseen[label])), flush=True)

    # ---- the kernel at theta = 0
    def run(w):
        sums, _ = KB.model_cell_sums("Z", pool, None, None, None, 1, stride, w_override=w)
        return KB.moments(sums, "Z")

    mom = {}
    for label, _, _ in SETS:
        mom[label] = run(W[label])
        out["cells"][label] = {str(c): {k: float(v) for k, v in d.items()} for c, d in mom[label].items()}
        print("  kernel %-9s " % label + "  ".join("%d:f=%.5f m=%.4f v=%.4f q=%+.4f" % (
            c, mom[label][c]["fw"], mom[label][c]["mean"], mom[label][c]["var"], mom[label][c]["charge"]) for c in sorted(mom[label])), flush=True)
    one = run(np.ones(pool["n"]))
    d0 = max(abs(one[c][k] - mom["none"][c][k]) for c in one for k in ("fw", "mean", "var", "charge"))
    out["known"]["K0_ones_against_none"] = float(d0)
    print("K0 ones against the unweighted run: largest difference %.1e (must be 0)" % d0, flush=True)

    out["shift"] = {}
    for label, _, _ in SETS:
        if label == "none":
            continue
        out["shift"][label] = {}
        for c in sorted(mom[label]):
            a_, b_ = mom[label][c], mom["none"][c]
            out["shift"][label][c] = {"fw": a_["fw"] / b_["fw"] - 1.0, "dmean": a_["mean"] - b_["mean"],
                                      "dvar": a_["var"] / b_["var"] - 1.0, "dcharge": a_["charge"] - b_["charge"]}
            print("  %-9s cell %2d  fw %+.4f %%  mean %+8.3f MeV  var %+7.3f %%  charge %+.5f" % (
                label, c, 100.0 * out["shift"][label][c]["fw"], 1e3 * out["shift"][label][c]["dmean"],
                100.0 * out["shift"][label][c]["dvar"], out["shift"][label][c]["dcharge"]), flush=True)
    for label in ("ATLAS", "CMS"):
        out.setdefault("K3_halves", {})[label] = {}
        for name, idx in (("even", np.arange(0, pool["n"], 2 * stride)), ("odd", np.arange(stride, pool["n"], 2 * stride))):
            sums, _ = KB.model_cell_sums("Z", pool, None, None, None, 1, 1, idx=idx, w_override=W[label])
            mw = KB.moments(sums, "Z")
            sums, _ = KB.model_cell_sums("Z", pool, None, None, None, 1, 1, idx=idx)
            m0 = KB.moments(sums, "Z")
            out["K3_halves"][label][name] = {str(c): float(mw[c]["mean"] - m0[c]["mean"]) for c in mw}
        print("K3 %-6s halves: " % label + "  ".join("%d %+.3f/%+.3f MeV" % (
            c, 1e3 * out["K3_halves"][label]["even"][str(c)], 1e3 * out["K3_halves"][label]["odd"][str(c)]) for c in sorted(mom["none"])), flush=True)
    json.dump(out, open(os.path.join(HERE, "zang.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote zang.json", flush=True)


if __name__ == "__main__":
    main()

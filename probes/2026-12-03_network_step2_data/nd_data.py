# -*- coding: utf-8 -*-
"""Data side of step two of the network route: per-row sums in four windows, same-sign pairs, side bands (probe; CPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Ziqing 2026-12-03: "do both, keep p = 1" (step two on data is the main line).  Step two adds GROUP rows to the phi rows
of version 1: for each (eta+, eta-, delta-phi) group, summed over phi+, the window mean and the window variance of the
mass.  On data a group row is a mixture of signal and background, so this pass keeps what a background subtraction
needs.  The design (windows, background, with reasons) is in nd_step2.py's docstring and in the design draft, 13.5.

Selections: exactly as version 1 (nc_data.py for the Z, nj_data.py for the J/psi): exactly two muons, opposite sign,
pT > 3.5 GeV, |eta| < 2.4; J/psi also softer muon >= 8 GeV and harder >= 13 GeV.  Rows (eta+, phi+, eta-, phi-),
8 x 12 x 8 x 12; ten folds by event_id mod 10.
Windows (index):
  0      the frozen window with soft edges, as version 1 (Z 81-101 GeV, tau 0.25 GeV; J/psi 2.95-3.25 GeV, tau 3.75 MeV)
  1,2,3  m0 +- n x sigma68 of the row's group, n = 1.5, 2, 2.5, soft edges of 0.025 x the half width (the frozen
         windows' own ratio); sigma68 from nd_windows.npz (the MODEL's mass at zero fields; no data looked at).
         Rows whose group has no sigma68 (no valid model group) get no entry in these windows.
Sums per fold, row, window:  s x^k (k = 0, 1, 2)  and  s^2 x^k (k = 0..4),  x = m - m0.  The second set is the
covariance of the first under Poisson fluctuations of the pairs.
Opposite-sign pairs: array "os".  Same-sign pairs (dimuon_pairs_ss_v1; no "positive muon": entered with weight 1/2 in
each of the two assignments, each assignment with its own group's window): array "ss".
J/psi side bands, opposite sign, hard edges: [m0 - 0.26, m0 - 0.17) and [m0 + 0.17, m0 + 0.26): array "band".

Known answers (written before the run):
  KD1  window 0, opposite sign: the six sums of version 1 (s, s x, s x^2, s^2, s^2 x, s^2 x^2) equal nc_data_Z.npz and
       nj_data_J.npz (its window 0) per fold and row: largest difference below 1e-9 of the fold's total of that sum's
       scale (sum s times h^k, h the window's half width).
  KD2  window 0, same sign: sum s per row equals ../2026-12-03_power_source/ps_data.npz's z_ss and j_ss, to 1e-9 of
       the total.
usage: python -B nd_data.py -> nd_data_Z.npz, nd_data_J.npz, nd_data.json   (reads nd_windows.npz)
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
sys.stdout.reconfigure(encoding="utf-8")

NE, NP, NF = 8, 12, 10
NBIN = NE * NP * NE * NP
NKEY = NE * NE * NP
DS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
COLS = ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")
RES = {"Z": dict(m0=91.1876, lo=81.0, hi=101.0, tau=0.25, read=(77.0, 105.0), steps=False),
       "J": dict(m0=3.0969, lo=2.95, hi=3.25, tau=0.00375, read=(2.80, 3.40), steps=True)}
BAND_J = (0.17, 0.26)                     # the J/psi side bands: m0 -+ [0.17, 0.26) GeV
EDGE = 0.025                              # soft edge / half width, as the frozen windows (0.25 / 10 and 0.00375 / 0.15)
_iep, _jp, _ien, _jn = np.unravel_index(np.arange(NBIN), (NE, NP, NE, NP))
KEY_OF_ROW = (_iep * NE + _ien) * NP + (_jn - _jp) % NP          # the (eta+, eta-, delta-phi) group of a row, as groups_of()


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))


def soft(m, lo, hi, tau):
    return sig((m - lo) / tau) * sig((hi - m) / tau)


def ie(e):
    return np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, NE - 1)


def jb(f):
    return np.clip(np.floor((f + np.pi) / (np.pi / 6.0)).astype(np.int64), 0, NP - 1)


def row_of(e_p, f_p, e_n, f_n):
    return ((ie(e_p) * NP + jb(f_p)) * NE + ie(e_n)) * NP + jb(f_n)


def parts(name, lo, hi, steps):
    """Pairs of a data set with exactly two muons, in acceptance, mass in [lo, hi); optionally above the trigger steps."""
    for p in sorted(glob.glob(os.path.join(DS, name, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= lo) & (m < hi)
            v = {k: np.asarray(d[k])[keep].astype(np.float64) for k in COLS}
            ev = np.asarray(d["event_id"])[keep].astype(np.int64)
            m = m[keep]
        acc = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4)
        if steps:
            acc &= (np.minimum(v["pt1"], v["pt2"]) >= 8.0) & (np.maximum(v["pt1"], v["pt2"]) >= 13.0)
        yield {k: y[acc] for k, y in v.items()}, m[acc], ev[acc]


def fill(out, cfg, hw, row, fold, m, weight):
    """Add the eight sums of every window for pairs of given row, fold, mass and overall weight (1 or 1/2)."""
    idx = fold * NBIN + row
    x = m - cfg["m0"]
    h = hw[:, KEY_OF_ROW[row]]                                   # [3, pairs]; NaN where the group has no window
    for wi in range(4):
        if wi == 0:
            s = soft(m, cfg["lo"], cfg["hi"], cfg["tau"])
        else:
            hh = h[wi - 1]
            ok = np.isfinite(hh)
            hs = np.where(ok, hh, 1.0)
            s = np.where(ok, soft(m, cfg["m0"] - hs, cfg["m0"] + hs, EDGE * hs), 0.0)
        s = s * weight
        s2 = s * s                                               # the variance of sum(weight s x^k) over Poisson pairs is sum((weight s)^2 x^2k)
        for a, w in enumerate((s, s * x, s * x * x, s2, s2 * x, s2 * x * x, s2 * x ** 3, s2 * x ** 4)):
            out[:, :, wi, a] += np.bincount(idx, weights=w, minlength=NF * NBIN).reshape(NF, NBIN)


def main():
    t0 = time.time()
    W = np.load(os.path.join(HERE, "nd_windows.npz"))
    rep = {"label": "probe, sandbox", "edge_over_half_width": EDGE, "band_J": BAND_J}
    for res, cfg in RES.items():
        hw = W["hw_" + res]                                      # [3, NKEY] half widths in GeV for n = 1.5, 2, 2.5
        os_, ss_ = np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 4, 8))
        band = np.zeros((NF, NBIN, 2))
        n_os = n_ss = 0
        for v, m, ev in parts("dimuon_pairs_v1", cfg["read"][0], cfg["read"][1], cfg["steps"]):
            pos1 = v["q1"] > 0
            pick = lambda a, b: (np.where(pos1, v[a], v[b]), np.where(pos1, v[b], v[a]))
            (ep, en), (fp, fn) = pick("eta1", "eta2"), pick("phi1", "phi2")
            row, fold = row_of(ep, fp, en, fn), ev % NF
            fill(os_, cfg, hw, row, fold, m, 1.0)
            n_os += m.size
            if res == "J":
                x = m - cfg["m0"]
                for b, sel in enumerate(((x >= -BAND_J[1]) & (x < -BAND_J[0]), (x >= BAND_J[0]) & (x < BAND_J[1]))):
                    band[:, :, b] += np.bincount((fold * NBIN + row)[sel], minlength=NF * NBIN).reshape(NF, NBIN)
        for v, m, ev in parts("dimuon_pairs_ss_v1", cfg["read"][0], cfg["read"][1], cfg["steps"]):
            fold = ev % NF
            fill(ss_, cfg, hw, row_of(v["eta1"], v["phi1"], v["eta2"], v["phi2"]), fold, m, 0.5)
            fill(ss_, cfg, hw, row_of(v["eta2"], v["phi2"], v["eta1"], v["phi1"]), fold, m, 0.5)
            n_ss += m.size
        # ---- known answers
        ref = np.load(os.path.join(PROBES, "2026-12-03_network_chain", "nc_data_Z.npz"))["sums"] if res == "Z" else \
            np.load(os.path.join(PROBES, "2026-12-03_network_joint", "nj_data_J.npz"))["sums"][0]
        mine = os_[:, :, 0, :][:, :, [0, 1, 2, 3, 4, 5]]          # s, s x, s x^2, s^2, s^2 x, s^2 x^2
        h0 = 0.5 * (cfg["hi"] - cfg["lo"])
        tot = ref[:, :, 0].sum(axis=1)                           # per fold
        kd1 = max(float(np.abs(mine[:, :, a] - ref[:, :, a]).max(axis=1).max() / (tot.min() * h0 ** (a % 3))) for a in range(6))
        ps = np.load(os.path.join(PROBES, "2026-12-03_power_source", "ps_data.npz"))
        ref_ss = ps["z_ss"] if res == "Z" else ps["j_ss"]
        if res == "J":                                           # ps_data read the same-sign J/psi pairs in 2.85-3.35 only: the soft window is zero outside
            pass
        kd2 = float(np.abs(ss_[:, :, 0, 0].sum(axis=0) - ref_ss).max() / max(ref_ss.sum(), 1e-300))
        tot_w = [float(os_[:, :, wi, 0].sum()) for wi in range(4)]
        tot_s = [float(ss_[:, :, wi, 0].sum()) for wi in range(4)]
        rep[res] = {"pairs_read_OS": int(n_os), "pairs_read_SS": int(n_ss), "sum_s_OS_per_window": tot_w, "sum_s_SS_per_window": tot_s,
                    "band_counts": [float(band[:, :, 0].sum()), float(band[:, :, 1].sum())],
                    "KD1_largest": kd1, "KD1_pass": bool(kd1 < 1e-9), "KD2_largest": kd2, "KD2_pass": bool(kd2 < 1e-9)}
        print("%s: OS pairs read %d, SS %d ; sum s per window (frozen, 1.5, 2, 2.5 sigma68): OS %s | SS %s ; bands %s ; KD1 %.1e -> %s ; KD2 %.1e -> %s   (%.0f s)"
              % (res, n_os, n_ss, " ".join("%.0f" % t for t in tot_w), " ".join("%.0f" % t for t in tot_s),
                 " ".join("%.0f" % t for t in rep[res]["band_counts"]), kd1, kd1 < 1e-9, kd2, kd2 < 1e-9, time.time() - t0), flush=True)
        np.savez_compressed(os.path.join(HERE, "nd_data_%s.npz" % res), os=os_, ss=ss_, band=band)
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(HERE, "nd_data.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

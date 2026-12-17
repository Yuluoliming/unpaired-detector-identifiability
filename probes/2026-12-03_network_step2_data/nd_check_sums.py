# -*- coding: utf-8 -*-
"""KD5: the data's narrow-window sums recomputed straight from the pairs, for a few rows (probe; CPU).

Label: probe, sandbox; my check (Fable).  Written 2026-12-03 after the main data run showed that the J/psi group rows
do not close, and BEFORE their residuals were looked at: it rules out (or finds) a wiring error of nd_data.py in the
windows that no earlier known answer covered (KD1 and KD2 only cover the frozen window).

For each resonance, the five rows with the most opposite-sign pairs: the sums  s, s x, s x^2  of the three sigma68
windows and the two side-band counts (J/psi) are recomputed here with separate lines, from the definition only:
    row      (eta+ bin, phi+ bin, eta- bin, phi- bin), eta bins of 0.6 from -2.4, phi bins of pi/6 from -pi
    group    (eta+ bin, eta- bin, (phi- bin - phi+ bin) mod 12)
    window   m0 +- h, h = nd_windows.npz's half width of the row's group; soft edges tau = 0.025 h:
             s(m) = 1 / (1 + exp(-(m - m0 + h)/tau)) / (1 + exp(-(m0 + h - m)/tau)),  x = m - m0
    bands    [m0 - 0.26, m0 - 0.17) and [m0 + 0.17, m0 + 0.26), counts
Pass: every recomputed number within 1e-9 (relative to the row's sum s times h^k) of nd_data_<res>.npz.
usage: python -B nd_check_sums.py -> nd_check_sums.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")
M0 = {"Z": 91.1876, "J": 3.0969}
READ = {"Z": (77.0, 105.0), "J": (2.80, 3.40)}


def main():
    W = np.load(os.path.join(HERE, "nd_windows.npz"))
    out = {"label": "probe, sandbox; KD5"}
    worst_all = 0.0
    for res in ("Z", "J"):
        z = np.load(os.path.join(HERE, "nd_data_%s.npz" % res))
        ref = z["os"].sum(axis=0)                                 # [row, window, 8]
        refb = z["band"].sum(axis=0)                              # [row, 2]
        rows = np.argsort(-ref[:, 0, 0])[:5]
        acc = {int(r): np.zeros((3, 3)) for r in rows}
        accb = {int(r): np.zeros(2) for r in rows}
        for p in sorted(glob.glob(os.path.join(DS, "part-*.npz"))):
            with np.load(p) as d:
                m = np.asarray(d["m"], float)
                two = np.asarray(d["nMuon"]) == 2
                pt1, pt2 = np.asarray(d["pt1"], float), np.asarray(d["pt2"], float)
                e1, e2 = np.asarray(d["eta1"], float), np.asarray(d["eta2"], float)
                f1, f2 = np.asarray(d["phi1"], float), np.asarray(d["phi2"], float)
                q1 = np.asarray(d["q1"], float)
            keep = two & (m >= READ[res][0]) & (m < READ[res][1]) & (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
            if res == "J":
                keep &= (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
            m, e1, e2, f1, f2, q1 = (a[keep] for a in (m, e1, e2, f1, f2, q1))
            plus_first = q1 > 0
            ep, en = np.where(plus_first, e1, e2), np.where(plus_first, e2, e1)
            fp, fn = np.where(plus_first, f1, f2), np.where(plus_first, f2, f1)
            ebin = lambda e: np.clip(np.floor((e + 2.4) / 0.6), 0, 7).astype(int)
            fbin = lambda f: np.clip(np.floor((f + math.pi) / (math.pi / 6.0)), 0, 11).astype(int)
            a, b, c, dd = ebin(ep), fbin(fp), ebin(en), fbin(fn)
            row = ((a * 12 + b) * 8 + c) * 12 + dd
            for r in acc:
                sel = row == r
                if not sel.any():
                    continue
                mm = m[sel]
                x = mm - M0[res]
                ra, rb, rc, rd = np.unravel_index(r, (8, 12, 8, 12))
                key = (ra * 8 + rc) * 12 + (rd - rb) % 12
                for wi in range(3):
                    h = float(W["hw_" + res][wi, key])
                    tau = 0.025 * h
                    s = 1.0 / (1.0 + np.exp(-(mm - M0[res] + h) / tau)) / (1.0 + np.exp(-(M0[res] + h - mm) / tau))
                    acc[r][wi] += [s.sum(), (s * x).sum(), (s * x * x).sum()]
                if res == "J":
                    accb[r] += [np.sum((x >= -0.26) & (x < -0.17)), np.sum((x >= 0.17) & (x < 0.26))]
        worst = 0.0
        for r in acc:
            ra, rb, rc, rd = np.unravel_index(r, (8, 12, 8, 12))
            key = (ra * 8 + rc) * 12 + (rd - rb) % 12
            for wi in range(3):
                h = float(W["hw_" + res][wi, key])
                for k in range(3):
                    worst = max(worst, abs(acc[r][wi][k] - ref[r, wi + 1, k]) / (ref[r, wi + 1, 0] * h ** k))
            if res == "J":
                worst = max(worst, float(np.abs(accb[r] - refb[r]).max()) / max(float(refb[r].sum()), 1.0))
        worst_all = max(worst_all, worst)
        out[res] = {"rows": [int(r) for r in acc], "pairs_in_the_frozen_window": [float(ref[r, 0, 0]) for r in acc], "largest_relative_difference": worst, "pass": bool(worst < 1e-9)}
        print("KD5 %s: rows %s ; largest relative difference %.1e -> %s" % (res, list(acc), worst, worst < 1e-9), flush=True)
    out["pass"] = bool(worst_all < 1e-9)
    json.dump(out, open(os.path.join(HERE, "nd_check_sums.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

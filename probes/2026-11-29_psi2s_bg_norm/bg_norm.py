# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): where the psi(2S) window background estimates part ways.

The psi(2S) weight chain records, per cell, B from the same-sign template (linear k fitted on the bins outside
|m - pole| >= 0.10, all pairs of the nMuon == 2 selection) with the template histogram above the muon steps,
and B_half_bands from the two control bands (densities, each band with its own width).  In cells 2, 7, 12, 17
(|eta| 0.6-1.2) the two differ by 32 to 50 per cent while on the all-pairs histograms of the resonance probe
they agree to 4 per cent.  This probe asks which side moves.

Known answers (written before running):
 K1  the chain reproduces: cell 2 k0 3.45, k1 -3.57, B 9,337, os_window 33,066, ss_window 2,697, half_bg 13,720.
 K2  the probe is the chain: the same load_regions, the same edges, the same fit, the same above-steps mask.

Predictions:
 P1  in cells 2, 7, 12, 17 the same-sign density in the window is below the bands by more than 20 per cent,
     and the opposite-sign to same-sign ratio in the bands is above 3.
 P2  the OS/SS profile against mass in those cells is not linear (the linear fit chi2/ndf is above 3), and the
     fitted k at the pole is below the ratio actually needed in the window by more than 20 per cent.
 P3  the window bins nearest the core (0.10 to 0.12 from the pole) carry more OS/SS than the fit, i.e. the
     leakage the fit cannot see is what tilts it; dropping those bins moves B by more than 10 per cent.

usage: python -B bg_norm.py        (one core, a few minutes)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-29_psi2s_weight"))
import jpsi_weights as W1  # noqa: E402
import psi2s_weight as PS  # noqa: E402

WIN, LOW, HIGH = PS.WIN, PS.LOW, PS.HIGH
POLE, CORE, EDGES = PS.POLE, PS.CORE, PS.EDGES
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)


def dens(n, lo, hi):
    return n / (hi - lo)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OS = PS.load_regions("dimuon_pairs_v1")
    SS = PS.load_regions("dimuon_pairs_ss_v1")
    abo, abs_ = W1.above(OS), W1.above(SS)
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    x = c - POLE
    keep = np.abs(x) >= CORE
    win = (c >= WIN[0]) & (c < WIN[1])
    print("rows OS %d SS %d ; above steps OS %d SS %d" % (OS["m"].size, SS["m"].size, abo.sum(), abs_.sum()))
    print("cell | OSwin OSlo OShi SSwin SSlo SShi | k0 k1 chi2/ndf | B_template B_bands ratio | ratioOS/SS win band")
    out = {}
    for cell in CELLS:
        so = OS["cell"] == cell
        ss = SS["cell"] == cell
        os_h = np.histogram(OS["m"][so], bins=EDGES)[0].astype(float)
        ss_h = np.histogram(SS["m"][ss], bins=EDGES)[0].astype(float)
        os_st = np.histogram(OS["m"][abo & so], bins=EDGES)[0].astype(float)
        ss_st = np.histogram(SS["m"][abs_ & ss], bins=EDGES)[0].astype(float)
        k0, k1, chi2, ndf = PS.fit_k(os_h, ss_h, x, keep)
        B = float(np.sum((k0 + k1 * x[win]) * ss_st[win]))
        os_win, os_lo, os_hi = os_st[win].sum(), os_st[(c >= LOW[0]) & (c < LOW[1])].sum(), os_st[(c >= HIGH[0]) & (c < HIGH[1])].sum()
        ss_win, ss_lo, ss_hi = ss_st[win].sum(), ss_st[(c >= LOW[0]) & (c < LOW[1])].sum(), ss_st[(c >= HIGH[0]) & (c < HIGH[1])].sum()
        bb = float(np.sum((k0 + k1 * x[win]) * ss_h[win]))
        bands = (WIN[1] - WIN[0]) * 0.5 * (dens(os_lo, *LOW) + dens(os_hi, *HIGH))
        print("%2d | %6.0f %5.0f %5.0f %5.0f %4.0f %4.0f | %6.3f %+6.3f %4.2f/%2d | %8.1f %8.1f %5.3f | %5.2f %5.2f"
              % (cell, os_win, os_lo, os_hi, ss_win, ss_lo, ss_hi, k0, k1, chi2 / max(ndf, 1), ndf, B, bands,
                 B / bands, os_win / max(ss_win, 1), (os_lo + os_hi) / max(ss_lo + ss_hi, 1)))
        out[cell] = dict(k0=k0, k1=k1, chi2=chi2, ndf=ndf, B=B, bands=bands, os_win=os_win, os_lo=os_lo, os_hi=os_hi,
                         ss_win=ss_win, ss_lo=ss_lo, ss_hi=ss_hi, B_all=bb)
    os_pool = np.zeros(c.size)
    ss_pool = np.zeros(c.size)
    for cell in CELLS:
        os_pool += np.histogram(OS["m"][OS["cell"] == cell], bins=EDGES)[0]
        ss_pool += np.histogram(SS["m"][SS["cell"] == cell], bins=EDGES)[0]
    k0, k1, chi2, ndf = PS.fit_k(os_pool, ss_pool, x, keep)
    print("pooled k0 %.5f k1 %+.5f chi2/ndf %.4f / %d" % (k0, k1, chi2 / max(ndf, 1), ndf))
    for cell in (2, 7, 12, 17, 3):
        so, ss = OS["cell"] == cell, SS["cell"] == cell
        os_st = np.histogram(OS["m"][abo & so], bins=EDGES)[0].astype(float)
        ss_st = np.histogram(SS["m"][abs_ & ss], bins=EDGES)[0].astype(float)
        print("--- cell %d bins (mass, OS, SS, OS/SS, k0+k1x)" % cell)
        for i in range(c.size):
            if not (c[i] >= 3.42 and c[i] <= 3.95):
                continue
            print("  %.3f %6.0f %5.0f %6.2f %6.2f" % (c[i], os_st[i], ss_st[i], os_st[i] / max(ss_st[i], 1), out[cell]["k0"] + out[cell]["k1"] * x[i]))
    json_out = os.path.join(HERE, "bg_norm.json")
    import json
    with open(json_out, "w") as f:
        json.dump({str(k): v for k, v in out.items()}, f, indent=1)
    print("wrote", json_out)


if __name__ == "__main__":
    main()
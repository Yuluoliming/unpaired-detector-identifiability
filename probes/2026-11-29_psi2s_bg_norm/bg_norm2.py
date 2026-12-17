# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the psi(2S) template must be fitted on the selection it serves.

bg_norm.py found: the chain fits k on ALL pairs of the nMuon == 2 selection but applies it to the same-sign
histogram ABOVE the muon steps (8, 13 GeV).  In the |eta| 0.6-1.2 cells the same-sign pairs are softer than the
opposite-sign ones, so the above-steps OS/SS ratio (5.1 in cell 2) is well above the all-pairs fit (3.45), and B
comes out 32-50 per cent low.  Here k is refitted on the above-steps histograms and B is compared with the two
control bands and with the chain.

Known answers (from bg_norm.py, written before running):
 K1  all-pairs fit: cell 2 k0 3.450 k1 -3.574 chi2/ndf 4.13, B 9,337.3, two bands 13,670, ratio 0.683.
 K2  the above-steps band ratio in cell 2 is (8650 + 5020) / (1450 + 1243) = 5.08.

Predictions:
 F1  with k fitted on the above-steps histograms, cell 2 B is within 5 per cent of the two-band estimate.
 F2  all eight cells agree between the above-steps template and the two bands within 10 per cent.
 F3  the above-steps fit chi2/ndf is 2 to 6, i.e. no better than the all-pairs one: the shape is not linear.
 F4  excluding the window-edge bins (0.10 to 0.12 from the pole) moves B by less than 10 per cent.

usage: python -B bg_norm2.py
"""
import json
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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OS = PS.load_regions("dimuon_pairs_v1")
    SS = PS.load_regions("dimuon_pairs_ss_v1")
    abo, abs_ = W1.above(OS), W1.above(SS)
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    x = c - POLE
    keep = np.abs(x) >= CORE
    keep2 = np.abs(x) >= 0.12
    win = (c >= WIN[0]) & (c < WIN[1])
    print("cell | B_all(k all pairs) B_st(k above steps) B_st_nocore B_bands | k0_st k1_st chi2/ndf | B_st/B_bands")
    out = {}
    for cell in CELLS:
        so, ss = OS["cell"] == cell, SS["cell"] == cell
        os_h = np.histogram(OS["m"][so], bins=EDGES)[0].astype(float)
        ss_h = np.histogram(SS["m"][ss], bins=EDGES)[0].astype(float)
        os_st = np.histogram(OS["m"][abo & so], bins=EDGES)[0].astype(float)
        ss_st = np.histogram(SS["m"][abs_ & ss], bins=EDGES)[0].astype(float)
        k0a, k1a, chi_a, ndf_a = PS.fit_k(os_h, ss_h, x, keep)
        Ba = float(np.sum((k0a + k1a * x[win]) * ss_st[win]))
        k0, k1, chi2, ndf = PS.fit_k(os_st, ss_st, x, keep)
        B = float(np.sum((k0 + k1 * x[win]) * ss_st[win]))
        k0b, k1b, chi_b, ndf_b = PS.fit_k(os_st, ss_st, x, keep2)
        B2 = float(np.sum((k0b + k1b * x[win]) * ss_st[win]))
        os_lo, os_hi = os_st[(c >= LOW[0]) & (c < LOW[1])].sum(), os_st[(c >= HIGH[0]) & (c < HIGH[1])].sum()
        bands = (WIN[1] - WIN[0]) * 0.5 * (os_lo / (LOW[1] - LOW[0]) + os_hi / (HIGH[1] - HIGH[0]))
        print("%2d | %9.1f %9.1f %9.1f %9.1f | %6.3f %+6.3f %4.2f/%2d | %5.3f"
              % (cell, Ba, B, B2, bands, k0, k1, chi2 / max(ndf, 1), ndf, B / bands))
        out[cell] = dict(B_all=Ba, B_st=B, B_st_nocore=B2, B_bands=float(bands), k0=k0, k1=k1, chi2=chi2, ndf=ndf,
                         k0_all=k0a, k1_all=k1a, chi2_all=chi_a, ndf_all=ndf_a, ratio_st=B / bands)
    with open(os.path.join(HERE, "bg_norm2.json"), "w") as f:
        json.dump({str(k): v for k, v in out.items()}, f, indent=1)
    print("wrote bg_norm2.json")


if __name__ == "__main__":
    main()
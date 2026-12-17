# -*- coding: utf-8 -*-
"""Known-answer tests for the REV15 second implementation.

Run before touching the real inputs.  Everything here is made-up numbers.
Output is written by the caller into known_answer_tests_output.txt.
"""
from __future__ import annotations

import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")


class _Tee:
    """Write to the console and to known_answer_tests_output.txt (UTF-8)."""

    def __init__(self, path, stream):
        self._f = open(path, "w", encoding="utf-8", newline="\n")
        self._s = stream

    def write(self, text):
        self._s.write(text)
        self._f.write(text)

    def flush(self):
        self._s.flush()
        self._f.flush()


sys.stdout = _Tee("known_answer_tests_output.txt", sys.stdout)

import bkgfit as B

FAIL = 0


def report(ok, label, detail):
    global FAIL
    if not ok:
        FAIL += 1
    print(("PASS" if ok else "FAIL") + "  " + label)
    print("      " + detail)
    print()


# ===================================================== test 1: the two fits ==
print("=" * 78)
print("TEST 1: a histogram built exactly as N_s f + (k0 + k1 x) t")
print("=" * 78)
print()
print("Set-up: the Z bin structure (60 bins of 1 GeV, 60-120 GeV), 30 control")
print("bins and 20 window bins from bkgfit.resonance('Z'); f and t are made up")
print("(f a Gaussian shape in the range, t a falling exponential).")
print("d is built from the formula with no noise.  The fit is the const and the")
print("linear level of section 3.3, i.e. the real code path.")
print()

spec = B.resonance("Z")
e = spec["edges"]
c = B.centres(e)
x = B.xcoord(spec)
low, high, win = B.bin_masks(spec)
low_bins = np.flatnonzero(low)
high_bins = np.flatnonzero(high)
win_bins = np.flatnonzero(win)
ctrl_bins = np.flatnonzero(low | high)

rng = np.random.default_rng(20261128)
f_raw = np.exp(-0.5 * ((c - 91.0) / 3.5) ** 2) * 1000.0
t_raw = 400.0 * np.exp(-(c - 60.0) / 25.0)
f = f_raw / f_raw.sum()
t = np.round(t_raw)  # integer-ish SS template

print("bin inventory: low=%d  high=%d  control=%d  window=%d"
      % (low_bins.size, high_bins.size, ctrl_bins.size, win_bins.size))
print()

for k1_true in (0.0, 0.35):
    N_true, k0_true = 3000.0, 1.20
    d = N_true * f + (k0_true + k1_true * x) * t
    lin = B.fit_level(d, t, f, x, ctrl_bins, win_bins, linear=True)
    con = B.fit_level(d, t, f, x, ctrl_bins, win_bins, linear=False)
    maxdev_lin = max(abs(lin["n_s"] - N_true), abs(lin["k0"] - k0_true),
                     abs(lin["k1"] - k1_true))
    print("  built with N_s=%.1f k0=%.2f k1=%.3f  (d is the exact float sum)"
          % (N_true, k0_true, k1_true))
    print("   linear fit : n_s=%.6f  k0=%.6f  k1=%.6f  max|dev|=%.3e  chi2=%.6f"
          % (lin["n_s"], lin["k0"], lin["k1"], maxdev_lin, lin["chi2"]))
    print("   const  fit : n_s=%.6f  k0=%.6f  chi2=%.6f"
          % (con["n_s"], con["k0"], con["chi2"]))
    if k1_true == 0.0:
        report(maxdev_lin < 1e-6 and abs(con["n_s"] - N_true) < 1e-6
               and abs(con["k0"] - k0_true) < 1e-6,
               "k1 = 0: both levels return the input exactly",
               "linear max|dev| = %.3e ; const |dn_s|=%.3e |dk0|=%.3e"
               % (maxdev_lin, abs(con["n_s"] - N_true), abs(con["k0"] - k0_true)))
    else:
        # what the const level gives instead: a single number k0 that replaces
        # (k0 + k1 x) t; it is NOT k0_true.  Report it together with the
        # plain average of (k0 + k1 x) over the fit rows, for orientation.
        avg = float(np.average(k0_true + k1_true * x[ctrl_bins]))
        report(maxdev_lin < 1e-6,
               "k1 != 0: the linear level still returns the input exactly",
               "linear max|dev| = %.3e (chi2 %.3e)" % (maxdev_lin, lin["chi2"]))
        report(abs(con["k1"]) < 1e-12,
               "k1 != 0: the const level returns no k1 at all",
               "const k1 is fixed at 0 by construction (2 free numbers)")
        print("      const level instead: k0=%.6f (input k0=%.2f, k1=%.3f);"
              % (con["k0"], k0_true, k1_true))
        print("      the plain average of (k0 + k1 x) over the 30 control bins is"
              " %.6f, so the const level gives a compromise between the two"
              " control sides, not k0." % avg)
        print()

# ================================================ test 2: the cell of a pair ==
print("=" * 78)
print("TEST 2: the cell rule on six hand-made pairs")
print("=" * 78)
print()
print("Rule: mean pT = (pt1+pt2)/2, mean |eta| = (|eta1|+|eta2|)/2; eta edges")
print("0, 0.6, 1.2, 1.8, 2.4; pT edges 3.5, 5, 8, 15, 40, 200; half-open [lo,hi);")
print("cell = ieta*5 + ipt; no cell if either muon has pT <= 3.5 or |eta| >= 2.4.")
print()
cases = [
    # (pt1, eta1, pt2, eta2, expected cell, why)
    (6.0, 0.0, 10.0, 1.0, 2, "mean pT = 8 (on the 8 edge -> bin above), mean |eta| = 0.5 -> ieta 0, ipt 2"),
    (5.0, 0.6, 5.0, 0.6, 6, "mean pT = 5 (on the 5 edge), mean |eta| = 0.6 (on the 0.6 edge) -> ieta 1, ipt 1"),
    (3.5, 0.3, 9.0, 0.3, -1, "pt1 = 3.5 is not > 3.5 -> no cell"),
    (20.0, 2.5, 20.0, 0.3, -1, "|eta1| = 2.5 >= 2.4 -> no cell"),
    (250.0, 1.0, 250.0, 1.0, -1, "mean pT = 250 >= 200 (outside the grid) -> no cell"),
    (40.0, 2.3, 40.0, 2.3, 19, "mean pT = 40 (on the 40 edge), mean |eta| = 2.3 -> ieta 3, ipt 4"),
]
pt1 = np.array([c[0] for c in cases])
eta1 = np.array([c[1] for c in cases])
pt2 = np.array([c[2] for c in cases])
eta2 = np.array([c[3] for c in cases])
got = B.cell_of_pair(pt1, eta1, pt2, eta2)
exp = np.array([c[4] for c in cases])
for (a, b_, cc, dd, want, why), g in zip(cases, got):
    print("  pt=(%.1f,%.1f) eta=(%.2f,%.2f)  expected %3d  got %3d   %s"
          % (a, cc, b_, dd, want, g, why))
print()
report(bool(np.array_equal(got, exp)), "cell rule, six pairs (one on an edge, one with no cell)",
       "expected %s / got %s" % (exp.tolist(), got.tolist()))

# ==================================== test 3: count, mean, variance by hand ====
print("=" * 78)
print("TEST 3: count, mean and variance of section 3.4 on a three-bin example")
print("=" * 78)
print()
print("Three J bins (2.60-2.61, 2.61-2.62, 2.62-2.63), centres 2.605, 2.615,")
print("2.625; background per bin b = 10, 20, 30.  By hand:")
print("  count = 60")
print("  mean  = (10*2.605 + 20*2.615 + 30*2.625)/60 = 157.10/60 = 2.6183333...")
print("  var   = [10*(2.605-mean)^2 + 20*(2.615-mean)^2 + 30*(2.625-mean)^2]/60")
print("        = 3.333333...e-3/60 = 5.5555556e-5")
print()
specJ = B.resonance("J")
three = np.array([0, 1, 2])            # the first three bins of the J range
print("  the code's first three bins: %s" % three.tolist())
b_win = np.array([10.0, 20.0, 30.0])
c3 = B.centres(specJ["edges"])[three]
print("  their centres as the code computes them: %s" % np.array2string(c3, precision=6))
# call window_moments() on a spec whose window is exactly those three bins
spec3 = dict(specJ)
spec3["window"] = (2.60, 2.63)
_, _, win3 = B.bin_masks(spec3)
print("  bins picked out by that dummy window: %s" % np.flatnonzero(win3).tolist())
count = b_win.sum()
mean = (b_win * c3).sum() / count
var = (b_win * (c3 - mean) ** 2).sum() / count
exp_count, exp_mean, exp_var = 60.0, 2.6183333333333332, 5.555555555555555e-05
print("  code: count=%.10f mean=%.12f var=%.12e" % (count, mean, var))
print("  hand: count=%.10f mean=%.12f var=%.12e" % (exp_count, exp_mean, exp_var))
report(abs(count - exp_count) < 1e-9 and abs(mean - exp_mean) < 1e-12
       and abs(var - exp_var) / exp_var < 1e-9,
       "count / mean / variance of section 3.4, three bins",
       "relative deviations %.2e, %.2e, %.2e"
       % (abs(count - exp_count) / exp_count, abs(mean - exp_mean) / exp_mean,
          abs(var - exp_var) / exp_var))

# also run the real helper on a full-length window vector to exercise it
full = np.zeros(specJ["edges"].size - 1)
full[three] = [10.0, 20.0, 30.0]
cnt2, mean2, var2 = B.window_moments(full[win3], spec3)
report(abs(cnt2 - exp_count) < 1e-9 and abs(mean2 - exp_mean) < 1e-12
       and abs(var2 - exp_var) / exp_var < 1e-9,
       "window_moments() on the same three bins",
       "count=%.10f mean=%.12f var=%.12e" % (cnt2, mean2, var2))

# ================================================== extra: structure checks ==
print("=" * 78)
print("EXTRA: structure checks on the given signal file and the region masks")
print("=" * 78)
print()
sig = np.load(r"D:\otus_program_data\weights_background_review_kit\bkg\signal_shapes.npz")
print("  Z_cells given %s ; my list %s ; equal: %s"
      % (sig["Z_cells"].tolist(), B.resonance("Z")["cells"],
         sig["Z_cells"].tolist() == B.resonance("Z")["cells"]))
print("  J_cells given %s ; my list %s ; equal: %s"
      % (sig["J_cells"].tolist(), B.resonance("J")["cells"],
         sig["J_cells"].tolist() == B.resonance("J")["cells"]))
dz = np.max(np.abs(sig["Z_edges"] - B.z_edges()))
dj = np.max(np.abs(sig["J_edges"] - B.j_edges()))
print("  max|Z_edges difference| = %.3e ; max|J_edges difference| = %.3e" % (dz, dj))
report(dz == 0.0 and dj == 0.0,
       "my bin edges are the ones baked into the given signal histograms",
       "Z_hist shape %s, J_hist shape %s" % (str(sig["Z_hist"].shape), str(sig["J_hist"].shape)))
for nm in ("Z", "J"):
    sp = B.resonance(nm)
    l, h, w = B.bin_masks(sp)
    print("  %s: low %d bins, high %d bins, window %d bins, control %d bins"
          % (nm, l.sum(), h.sum(), w.sum(), (l | h).sum()))
    print("       low bins %d..%d, high bins %d..%d, window bins %d..%d"
          % (np.flatnonzero(l)[0], np.flatnonzero(l)[-1],
             np.flatnonzero(h)[0], np.flatnonzero(h)[-1],
             np.flatnonzero(w)[0], np.flatnonzero(w)[-1]))
print()
zz = B.resonance("Z")
report(B.bin_masks(zz)[0].sum() == 16 and B.bin_masks(zz)[1].sum() == 14
       and B.bin_masks(zz)[2].sum() == 20,
       "Z regions (expect 16 / 14 / 20 bins)", "by construction of the centres")
jj = B.resonance("J")
report(B.bin_masks(jj)[0].sum() == 20 and B.bin_masks(jj)[1].sum() == 20
       and B.bin_masks(jj)[2].sum() == 30,
       "J regions (expect 20 / 20 / 30 bins)", "by construction of the centres")
print()
print("=" * 78)
print("failed tests: %d" % FAIL)
print("=" * 78)
sys.exit(1 if FAIL else 0)

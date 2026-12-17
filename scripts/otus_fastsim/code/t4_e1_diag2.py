# -*- coding: utf-8 -*-
"""Diagnostic 2: inspect one per-bin MC histogram and its fit against the inclusive one."""
import os
import sys
import time

import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402
import t4_e1_mc as M  # noqa: E402


def main():
    t0 = time.time()
    edges = af.REGIONS["z"]["m_edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist = {role: np.zeros(C.hist_shape("z"), dtype=np.int64) for role in ("plus", "minus")}
    incl = np.zeros(edges.size - 1, dtype=np.int64)
    with uproot.open(M.MC) as fh:
        for ch in fh[M.TREE].iterate(expressions=M.BRANCHES, step_size=1000000, library="ak"):
            d = M.select_z(ch)
            m = d["m"]
            if not m.size:
                continue
            im = np.searchsorted(edges, m, side="right") - 1
            ok = (im >= 0) & (im < incl.size)
            incl += np.bincount(im[ok], minlength=incl.size)
            ones = np.ones(m.size, dtype=bool)
            C.add_pairs(hist["plus"], "z", m, d["pt_p"], d["eta_p"], d["phi_p"], ones)
            C.add_pairs(hist["minus"], "z", m, d["pt_m"], d["eta_m"], d["phi_m"], ones)
    print("built (%.1fs)" % (time.time() - t0))
    for role in ("plus", "minus"):
        tot = hist[role].sum(axis=(0, 2, 3))
        print(role, "sum over eta of hist:", tot, " total", hist[role].sum(), "incl", incl.sum())
    b = {"category": "b", "role": "minus", "eta_idx": 3, "phi_idx": 11, "pt_col": None}
    sl = C.slice_counts(hist["minus"], b)
    m = (centers >= 76) & (centers <= 106)
    print("per-bin slice: window N=%d mean=%.3f argmax=%.2f" % (
        sl[m].sum(), (sl[m] * centers[m]).sum() / max(sl[m].sum(), 1), centers[m][np.argmax(sl[m])]))
    for lab, counts in (("per-bin", sl), ("inclusive", incl)):
        r = af.fit_hist(counts, af.REGIONS["z"], "voigt", tag=lab, pdg=af.PDG["z"])
        print("%-9s N=%d mu=%.4f+-%.4f sigma=%.3f gam=%.3f A=%.1f chi2ndf~%.2f" % (
            lab, r["n_window"], r["mu"], r["mu_err"], r["sigma"], r["gamma"],
            r["amplitude"], 0.0))
    # repeat the per-bin fit with different starting points to expose local minima
    x = centers[m]; y = sl[m].astype(float)
    from scipy import optimize
    f = af.gauss_model(float(np.mean(x)), "voigt")
    base = float(np.median(np.sort(y)[:max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    for mu0 in (90.6, 90.9, 91.2, 91.4):
        try:
            popt, pcov = optimize.curve_fit(f, x, y, p0=[peak, mu0, 1.0, 1.2, base, 0.0, 0.0],
                                            bounds=([0.0, 76.0, 0.05, 0.05, 0.0, -np.inf, -np.inf],
                                                    [np.inf, 106.0, 15.0, 25.0, np.inf, np.inf, np.inf]),
                                            maxfev=200000)
            print("  p0 mu=%.1f -> mu=%.4f+-%.4f sigma=%.3f gam=%.3f A=%.1f" % (
                mu0, popt[1], np.sqrt(pcov[1, 1]), popt[2], popt[3], popt[0]))
        except Exception as e:
            print("  p0 mu=%.1f failed %s" % (mu0, e))
    return 0


if __name__ == "__main__":
    sys.exit(main())

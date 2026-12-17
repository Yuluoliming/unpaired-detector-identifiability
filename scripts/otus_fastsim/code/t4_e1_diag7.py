# -*- coding: utf-8 -*-
"""Diagnostic 7: stability of the fallback Z model on the 12 phi bins of one eta bin."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402
import t4_e1_fitfallback as FB  # noqa: E402

CACHE = os.path.join(os.environ.get("TEMP", "."), "t4_e1_mc_hist.npz")


def main():
    z = np.load(CACHE)
    hist = z["minus"]
    edges = af.REGIONS["z"]["m_edges"]
    mus, sigs, ns = [], [], []
    for ip in range(12):
        cnt = C.slice_counts(hist, {"category": "b", "role": "minus", "eta_idx": 3,
                                    "phi_idx": ip, "pt_col": None})
        r = FB.fit_bw_gauss_lin(cnt, edges, tag="phi%d" % ip)
        mus.append(r["mu"]); sigs.append(r["sigma"]); ns.append(r["n_window"])
        print("phi %2d N=%7d mu=%.4f+-%.4f sigma=%.3f+-%.3f chi2/ndf=%.2f conv=%s %s" % (
            ip, r["n_window"], r["mu"], r["mu_err"], r["sigma"], r["sigma_err"],
            r["chi2_ndf"], r["converged"], r["error"] or ""))
    mus = np.array(mus)
    print("scatter mu: std %.4f GeV range %.3f..%.3f (mean %.4f)" % (
        mus.std(), mus.min(), mus.max(), mus.mean()))
    parent = hist[:, 6:8, :, :].sum(axis=(1, 2, 3))
    r = FB.fit_bw_gauss_lin(parent, edges, tag="parent")
    print("parent eta 1.2-2.4 all phi: N=%d mu=%.4f+-%.4f sigma=%.3f chi2/ndf=%.2f" % (
        r["n_window"], r["mu"], r["mu_err"], r["sigma"], r["chi2_ndf"]))
    incl = z["incl"]
    r = FB.fit_bw_gauss_lin(incl, edges, tag="inclusive")
    print("inclusive: N=%d mu=%.4f+-%.4f sigma=%.3f chi2/ndf=%.2f" % (
        r["n_window"], r["mu"], r["mu_err"], r["sigma"], r["chi2_ndf"]))
    # thinning test on the parent eta slice with the fallback model
    rng = np.random.default_rng(7)
    p = parent.astype(float)
    N = int(np.sum([C.slice_counts(hist, {"category": "b", "role": "minus", "eta_idx": 3,
                                         "phi_idx": 0, "pt_col": None}).sum()]))
    vals = []
    for _ in range(15):
        thin = rng.binomial(parent.astype(np.int64), N / parent.sum())
        vals.append(FB.fit_bw_gauss_lin(thin, edges)["mu"])
    vals = np.array(vals)
    print("thinned parent to N=%d: mu std %.4f range %.3f..%.3f" % (
        N, vals.std(), vals.min(), vals.max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

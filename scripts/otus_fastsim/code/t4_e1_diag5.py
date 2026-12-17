# -*- coding: utf-8 -*-
"""Diagnostic 5 (data J/psi): is the per-bin peak scatter statistical or a fitter bias?

Builds the J/psi histograms, fits the inclusive one, fits the 12 phi bins of one eta
slice, then thins the inclusive histogram to the same per-bin statistics and refits
12 times.  Compares the scatter.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402

DSET = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1"


def main():
    shards = sorted(f for f in os.listdir(DSET) if f.startswith("part-") and f.endswith(".npz"))
    hist = np.zeros(C.hist_shape("jpsi"), dtype=np.int64)
    incl = np.zeros(len(af.REGIONS["jpsi"]["m_edges"]) - 1, dtype=np.int64)
    for sh in shards:
        z = np.load(os.path.join(DSET, sh))
        m = np.asarray(z["m"], dtype=np.float64)
        pt1 = np.asarray(z["pt1"], dtype=np.float64)
        pt2 = np.asarray(z["pt2"], dtype=np.float64)
        e1 = np.asarray(z["eta1"], dtype=np.float64)
        e2 = np.asarray(z["eta2"], dtype=np.float64)
        f1 = np.asarray(z["phi1"], dtype=np.float64)
        f2 = np.asarray(z["phi2"], dtype=np.float64)
        q1 = np.asarray(z["q1"], dtype=np.int64)
        pos = q1 > 0
        pt_p, pt_m = np.where(pos, pt1, pt2), np.where(pos, pt2, pt1)
        eta_p, eta_m = np.where(pos, e1, e2), np.where(pos, e2, e1)
        phi_p, phi_m = np.where(pos, f1, f2), np.where(pos, f2, f1)
        sel = C.selection_mask("jpsi", m, pt_p, eta_p, pt_m, eta_m)
        im = np.searchsorted(af.REGIONS["jpsi"]["m_edges"], m[sel], side="right") - 1
        ok = (im >= 0) & (im < incl.size)
        incl += np.bincount(im[ok], minlength=incl.size)
        C.add_pairs(hist, "jpsi", m, pt_p, eta_p, phi_p, sel)
    r0 = af.fit_hist(incl, af.REGIONS["jpsi"], "gauss", tag="incl", pdg=af.PDG["jpsi"])
    print("inclusive: N=%d mu=%.6f+-%.6f sigma=%.5f" % (
        r0["n_window"], r0["mu"], r0["mu_err"], r0["sigma"]))

    e = 3
    print("12 phi bins of eta8 %d (%.1f..%.1f):" % (e, C.ETA8_EDGES[e], C.ETA8_EDGES[e + 1]))
    mus, errs, sigs, Ns = [], [], [], []
    for ip in range(12):
        cnt = hist[:, e, ip, :].sum(axis=1)
        r = af.fit_hist(cnt, af.REGIONS["jpsi"], "gauss", tag="bin%d" % ip, pdg=af.PDG["jpsi"])
        mus.append(r["mu"]); errs.append(r["mu_err"]); sigs.append(r["sigma"]); Ns.append(r["n_window"])
    mus, errs, sigs, Ns = map(np.array, (mus, errs, sigs, Ns))
    print("  N med %.0f  mu mean %.6f std %.6f (quoted err med %.6f) sigma med %.5f" % (
        np.median(Ns), mus.mean(), mus.std(), np.median(errs), np.median(sigs)))
    print("  mu:", np.round((mus - r0["mu"]) * 1e3, 3), " MeV relative to inclusive")

    # thin the *same* eta slice (all phi) to the same N and refit
    full = hist[:, e, :, :].sum(axis=(1, 2))
    N = int(np.median(Ns))
    rng = np.random.default_rng(11)
    tm = []
    for rep in range(12):
        thin = rng.binomial(full, N / max(full.sum(), 1))
        r = af.fit_hist(thin, af.REGIONS["jpsi"], "gauss", tag="t%d" % rep, pdg=af.PDG["jpsi"])
        tm.append(r["mu"])
    tm = np.array(tm)
    print("thinned same-eta slice to N=%d: mu std %.6f  range %.6f..%.6f" % (
        N, tm.std(), tm.min(), tm.max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

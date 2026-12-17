# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): test of the reading of jpsi_cells_7_8_profile.py.

Reading: the found weight is a staircase in |y| (the table T1 has |y| bins of 0.3, T2 bins of 0.3 in |eta| of the
harder muon), the truth is smooth in |y|; inside a bin the found weight is flat where the truth slopes.  In the
cells 7 and 8 the softer muon's highest |eta| gets 3 to 4% too much weight, and the resolution is worse there.
(This also explains why splitting the spectrum's |y| bins from 0.6 to 0.3 changed nothing in jpsi_weights_v3.py:
T1 had 0.3 already.)

Test, plain truth, pseudo-data set a: the same chain with the |y| bins of T1 halved (0.15), and with those of T1
and the |eta| bins of T2 both halved.  If the staircase is the cause, a step half as wide leaves a slope error
half as large over half the range: the effect should fall by about four.

Written before looking (2026-11-28, 16:40):
 F1  the reference reproduces jpsi_cells_7_8.py's "a, plain": variance of cells 7, 8 at +0.47, +0.59.
 F2  with T1's |y| bins halved the variance of cells 7 and 8 is below +0.20 and +0.25 (a factor 2.4 or more).
     Probability 0.6.
 F3  halving T2's bins as well changes cells 7, 8 by less than 0.1 more.  Probability 0.6.

usage: python -B jpsi_cells_7_8_fine.py     (GPU)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpsi_cells_7_8 as J  # noqa: E402

W1, W2, V3, S5, GG, F, P2, CELLS, Y5, LINE = J.W1, J.W2, J.V3, J.S5, J.GG, J.F, J.P2, J.CELLS, J.Y5, J.LINE
Y_FINE = np.concatenate([np.round(np.arange(0.0, 2.401, 0.15), 2), [10.0]])
H_FINE = np.round(np.arange(0.0, 2.401, 0.15), 2)


def rake(D, M, w0, scheme, e_h, rounds=40):
    """W2.rake with the scheme of T1 and the |eta| edges of T2 as arguments."""
    idx2 = lambda d: (np.clip(np.searchsorted(W2.E_D, d["dphi"], side="right") - 1, 0, len(W2.E_D) - 2) * (len(e_h) - 1)
                      + np.clip(np.searchsorted(e_h, d["abs_eta_hi"], side="right") - 1, 0, len(e_h) - 2))
    nb2 = (len(W2.E_D) - 1) * (len(e_h) - 1)
    d8, m8 = W1.above(D), (w0 > 0) & (M["mass"] >= 2.95) & (M["mass"] < 3.25)
    i1d, nb1 = P2.index_nd(W1.sub(D, d8), scheme)
    i1m, _ = P2.index_nd(M, scheme)
    i2d, i2m = idx2(W1.sub(D, d8)), idx2(M)
    tg1 = np.clip(np.bincount(i1d, weights=D["w"][d8], minlength=nb1), 0, None)
    tg2 = np.bincount(i2d, weights=D["w"][d8], minlength=nb2)
    t1, t2, move, k = np.ones(nb1), np.ones(nb2), np.inf, 0
    for k in range(1, rounds + 1):
        mw = np.bincount(i1m[m8], weights=(w0 * t2[i2m])[m8], minlength=nb1)
        n1 = np.divide(tg1, mw, out=np.zeros(nb1), where=mw > 0)
        mw2 = np.bincount(i2m[m8], weights=(w0 * n1[i1m])[m8], minlength=nb2)
        ok = (tg2 >= 100.0) & (mw2 > 0)
        n2 = np.where(ok, tg2 / np.where(ok, mw2, 1.0), 1.0)
        n2 = n2 / (n2[ok] * tg2[ok]).sum() * tg2[ok].sum()
        both = (n1 > 0) & (t1 > 0)
        move = max(np.max(np.abs(np.log(n1[both] / t1[both]))) if both.any() else 0.0, np.max(np.abs(np.log(n2 / t2))))
        t1, t2 = n1, n2
        if move < 1e-4:
            break
    return w0 * t1[i1m] * t2[i2m], k, float(move)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(glob.glob(os.path.join(W1.DATA, "hi_*.bin")))
    M, B = W1.load(files[:100], "model_hi_000_100"), W1.load(files[100:130], "pseudo_hi_100_130")
    b = (M["pt_pre"] / 30.0) ** 4
    D = P2.load_data()
    n_data = D["w"][W1.above(D)].sum()
    with open(os.path.join(HERE, "jpsi_weights.json"), encoding="utf-8") as f:
        sig = {int(k): v["data_signal"] for k, v in json.load(f)["check_1"]["cells"].items()}
    wb = J.truth(B, (B["pt_pre"] / 30.0) ** 4, "plain")
    win = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
    Dk = W1.sub(B, win)
    Dk["w"] = wb[win] * (n_data / wb[win & W1.above(B)].sum())
    # the spectrum part of the chain, as V3.chain
    agg_all = S5.aggregate(M, b, Y5)
    kc = (S5.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (S5.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    r = S5.fit({k: v[kc] for k, v in agg_all.items()}, S5.data_hists(Dk, (Dk["mu_lo"] >= 8.5) & (Dk["mu_hi"] >= 13.5), Y5), 14.0, 20.0, Y5)
    m8 = W1.above(M)
    w0 = np.zeros(M["mass"].size)
    w0[m8] = S5.row_weights(W1.sub(M, m8), b[m8], r)
    s3 = list(F.S3)
    fine = [s3[0], s3[1], ("absy", Y_FINE)]
    sets = {}
    for name, scheme, e_h in (("reference (0.3, 0.3)", s3, W2.E_H), ("T1 halved (0.15, 0.3)", fine, W2.E_H), ("both halved (0.15, 0.15)", fine, H_FINE)):
        sets[name], rounds, move = rake(Dk, M, w0, scheme, e_h)
        print("%-26s tables: %d rounds, last move %.1e" % (name, rounds, move), flush=True)
    names = list(sets)
    sets["truth"] = np.where(m8, J.truth(M, b, "plain"), 0.0)
    keep = np.flatnonzero(m8)[:W2.N_USE]
    GG.setup()
    ks = V3.kernel_stats(M, keep, sets, [74210901])
    ref, res = ks["truth"], {"cells": {}, "line": LINE}
    print("\ncell | chain minus truth in the data's errors, mean and variance, for: " + " ; ".join(names))
    for i, c in enumerate(CELLS):
        if not (ref["weight"][i] > 0 and sig.get(c, 0) > 100):
            continue
        e_mean, e_var = np.sqrt(ref["var"][i] / sig[c]), np.sqrt((ref["m4c"][i] - ref["var"][i] ** 2) / sig[c])
        row = {n: [float((ks[n]["mean"][i] - ref["mean"][i]) / e_mean), float((ks[n]["var"][i] - ref["var"][i]) / e_var)] for n in names}
        res["cells"][str(c)] = row
        print(" %4d | " % c + " ; ".join("%+.2f %+.2f" % tuple(row[n]) for n in names))
    res["worst_in_errors"] = {n: float(max(max(abs(v[n][0]), abs(v[n][1])) for v in res["cells"].values())) for n in names}
    print(" largest | " + " ; ".join("%.2f" % res["worst_in_errors"][n] for n in names) + "   line %.2f" % LINE)
    with open(os.path.join(HERE, "jpsi_cells_7_8_fine.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): why the variance of the cells 7 and 8 is 0.54 and 0.66 of the
data's error off in the known answer of the J/psi weights (jpsi_weights_v3.py, five |y| bins).

Ziqing's reading (2026-11-28): the cause is on the data side.  In a known answer the "data" are the pseudo-data:
30 gun files with a made-up truth.  Two ways the pseudo-data can be the cause, tested separately.

 (1) their size.  The tables are fitted to the pseudo-data, so the found weights carry the pseudo-data's
     fluctuations.  Test: three independent sets of 30 files (a = the old one, b, c) and the three together.
     If it is the size: b and c scatter around zero, and the 90 files are smaller than a by about sqrt(3).
     If it is not: the three sets agree.
 (2) what the made-up truth contains that the method does not describe.  Test on set a, one piece removed at a
     time; the truth applied to the model rows changes with it:
       full       spectrum with an index that keeps changing below 22 GeV, trigger paths with a 17 GeV step,
                  efficiency falling with the opening angle      (the old known answer)
       no step    trigger = 1 above the cuts
       no angle   no dependence on the opening angle
       frozen     the spectrum's index frozen below 24 GeV (spectrum_fit2.lns_true_c); the method assumes the
                  index constant below 22 GeV (delta = 0)
       plain      all three removed
 Readings as in jpsi_weights_v3.py: per cell after the kernel, chain minus truth, mean and variance in the
 data's statistical errors (errors from the full truth's moments); line 0.32.  Also the effective size of the
 pseudo-data per cell, (sum w)^2 / sum w^2, over the data's signal count.

Written before looking (2026-11-28, 16:00):
 J1  the effective size of a 30-file set in the cells 7 and 8 is above the data's signal count.  Probability 0.6.
 J2  the three sets agree: the variance of cells 7 and 8 stays between +0.3 and +0.9 in b and c.  Probability
     0.6 (so: not the size).  All variances but one were positive in the old run, which does not look like noise.
 J3  "frozen" brings the variance of cells 7 and 8 below 0.32; "no step" and "no angle" do not.  Probability 0.4.
 J4  "plain" has every cell within 0.32 in mean and variance.  Probability 0.6.

usage: python -B jpsi_cells_7_8.py     (GPU)
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpsi_weights_v3 as V3  # noqa: E402

W1, W2, S5, GG, F, T, P2, CELLS, Y5, LINE = V3.W1, V3.W2, V3.S5, V3.GG, V3.F, V3.T, V3.P2, V3.CELLS, V3.Y5, V3.LINE
G = W1.G
ANGLE = lambda d: np.clip(1.075 - 0.5 * d["dphi"], 0.85, 1.10)
KINDS = ("full", "no step", "no angle", "frozen", "plain")


def truth(X, bX, kind):
    lns = G.lns_true_c if kind in ("frozen", "plain") else F.lns_true
    w = bX * np.exp(lns(X["pt_pre"], X["absy_pre"]))
    if kind not in ("no step", "plain"):
        w = w * T.trigger_paths(X["mu_lo"], X["mu_hi"])
    if kind not in ("no angle", "plain"):
        w = w * ANGLE(X)
    return w


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(W1.DATA, "hi_*.bin")))
    M = W1.load(files[:100], "model_hi_000_100")
    B = {"a": W1.load(files[100:130], "pseudo_hi_100_130"), "b": W1.load(files[130:160], "pseudo_hi_130_160"), "c": W1.load(files[160:190], "pseudo_hi_160_190")}
    B["abc"] = {k: np.concatenate([B[s][k] for s in "abc"]) for k in B["a"]}
    b = (M["pt_pre"] / 30.0) ** 4
    D = P2.load_data()
    n_data = D["w"][W1.above(D)].sum()
    with open(os.path.join(HERE, "jpsi_weights.json"), encoding="utf-8") as f:
        sig = {int(k): v["data_signal"] for k, v in json.load(f)["check_1"]["cells"].items()}
    m8 = W1.above(M)
    sets, res = {}, {"effective_size_over_data": {}, "spectrum_index_at_30": {}}

    def pseudo(X, kind):
        wb = truth(X, (X["pt_pre"] / 30.0) ** 4, kind)
        win = (X["mass"] >= 2.95) & (X["mass"] < 3.25)
        Dk = W1.sub(X, win)
        Dk["w"] = wb[win] * (n_data / wb[win & W1.above(X)].sum())
        return Dk

    runs = [("set " + s, s, "full") for s in ("a", "b", "c", "abc")] + [("a, " + k, "a", k) for k in KINDS[1:]]
    for name, s, kind in runs:
        Dk = pseudo(B[s], kind)
        r, w, _, _, rounds, move = V3.chain(Dk, M, b, Y5)
        sets[name] = w
        res["spectrum_index_at_30"][name] = [float(x) for x in r["par"][:, 1]]
        ab = W1.above(Dk)
        neff = {}
        for c in CELLS:
            k = ab & (Dk["cell"] == c)
            if k.sum() > 10 and sig.get(c, 0) > 100:
                neff[c] = float(Dk["w"][k].sum() ** 2 / np.sum(Dk["w"][k] ** 2) / sig[c])
        res["effective_size_over_data"][name] = neff
        print("%-12s chi2 %.0f / %d ; index at 30: %s ; tables: %d rounds, last move %.1e ; effective size over the data, cells 7, 8: %.2f %.2f" % (
            name, r["chi2"], r["bins"] - r["parameters"], " ".join("%.2f" % x for x in r["par"][:, 1]), rounds, move, neff.get(7, 0), neff.get(8, 0)), flush=True)
    for kind in KINDS:
        sets["truth " + kind] = np.where(m8, truth(M, b, kind), 0.0)

    keep = np.flatnonzero(m8)[:W2.N_USE]
    GG.setup()
    ks = V3.kernel_stats(M, keep, sets, [74210901])
    ref = ks["truth full"]
    res["cells"], res["line"] = {}, LINE
    names = [n for n, _, _ in runs]
    print("\ncell | chain minus truth in the data's errors, mean and variance, for: " + " ; ".join(names))
    worst = {n: 0.0 for n in names}
    for i, c in enumerate(CELLS):
        if not (ref["weight"][i] > 0 and sig.get(c, 0) > 100):
            continue
        e_mean, e_var = np.sqrt(ref["var"][i] / sig[c]), np.sqrt((ref["m4c"][i] - ref["var"][i] ** 2) / sig[c])
        row = {}
        for n, s, kind in runs:
            tr = ks["truth " + kind]
            row[n] = [float((ks[n]["mean"][i] - tr["mean"][i]) / e_mean), float((ks[n]["var"][i] - tr["var"][i]) / e_var)]
            worst[n] = max(worst[n], abs(row[n][0]), abs(row[n][1]))
        res["cells"][str(c)] = row
        print(" %4d | " % c + " ; ".join("%+.2f %+.2f" % tuple(row[n]) for n in names))
    res["worst_in_errors"] = worst
    print(" largest | " + " ; ".join("%-11.2f" % worst[n] for n in names) + "   line %.2f" % LINE)
    res["seconds"] = float(time.time() - t0)
    with open(os.path.join(HERE, "jpsi_cells_7_8.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

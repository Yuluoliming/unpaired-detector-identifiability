# -*- coding: utf-8 -*-
"""Probe, attempt 3 (sandbox seeds; numbers not to be quoted): the spectrum below the plateau, with the trigger
written as a product of one efficiency per muon.

Ziqing, 2026-11-28: this direction is worth a try.  Idea: efficiency(pair) = e1(softer muon pT) x e2(harder muon
pT), both equal to 1 above an anchor (L1, H1) and free, bin by bin, below it.  The spectrum before radiation is
the curve of attempt 2 above 22 GeV; below 22 GeV its index is the curve's index at 22 GeV plus one free number
"delta" (delta = 0 is "freeze"; "continue" corresponds to roughly -0.4 x curvature).  Everything is fitted
together to the data's counts in (softer muon pT), (harder muon pT) and (pair pT, |y|); for a model that is a
product of factors this matching of margins is the Poisson maximum-likelihood fit.  The error of delta comes from
the chi2 of the three-dimensional table (softer pT, harder pT, |y|) at delta +- 0.5.

What can go wrong, and is tested: the product form cannot be checked for the pairs below the steps (we do not know
which trigger recorded them).  World "d" of the known answer breaks it on purpose: pairs that fail the two steps
are kept with an efficiency that rises with the PAIR pT, 0.03 x pT / 15 GeV.

Written before looking (2026-11-28, 00:10):
 R1  truth a (index keeps falling): delta between -0.9 and -0.3.  Truth c (frozen below 24): between -0.1 and +0.4.
     The two differ by more than 3 times the error.
 R2  truth a, product trigger: fitted e1 below the step within 10% of the true 0.05-level value bin by bin
     (softer muon bins below 7.5 GeV); same for e2 against its 0.15 level (harder muon bins below 12 GeV).
 R3  world d (not a product): delta lower than in the product world by 0.5 to 1.5, and chi2/ndf of the table
     higher by less than 30% - the fit does not notice.
 R4  mean mass in the four low-pT cells, against "true spectrum + step 4": within 0.02 MeV in the two product
     worlds; off by 0.03 to 0.12 MeV in world d.
 R5  data: error of delta below 0.3; delta between -1.5 and +1.0.
 R6  data: delta moves by less than 0.5 between the anchors (10, 15) and (11, 16), and by less than twice its
     error between the two halves of the data.
 R7  data: chi2/ndf of the table below 3.
 R8  data: fitted e1 and e2 do not fall with muon pT by more than 10% from one bin to the next.

After the first run of the known answer (00:12): R3 was wrong in both halves.  In world d the fit broke down
(delta +10.5) and chi2/ndf went from 4.9 to 1024: the fit DOES notice, because pairs with one muon below its step
reach pair pT far above 22 GeV, where the spectrum is pinned by the plateau.  A harder case is added, world "e":
the product form holds whenever at least one muon is above its step, and fails only where both are below (softer
< 8 and harder < 13, pair pT below about 21 GeV), where the efficiency is multiplied by (pair pT / 21)^2.
Written before looking at world e:
 R9  delta lower than in the product world by 1 to 3; chi2/ndf within 30% of the product world's (not noticed);
     mean mass in the four low-pT cells off by -0.05 to -0.25 MeV.

usage: python -B spectrum_fit3.py ka|data <folder with the .bin files>
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spectrum_fit as F  # noqa: E402
import spectrum_fit2 as G  # noqa: E402

P1, P2, q = F.P1, F.P2, F.q
E_LO, E_HI = np.array(P2.E_LO, dtype=np.float64), np.array(P2.E_HI, dtype=np.float64)
NLO, NHI = len(E_LO) - 1, len(E_HI) - 1
_e = [10.0]
while _e[-1] * 1.10 < 64.0:
    _e.append(_e[-1] * 1.10)
PT_EDGES = np.array(_e + [64.0])
K = len(PT_EDGES) - 1
NPRE = 120
PRE_EDGES = np.exp(np.linspace(np.log(8.99), np.log(150.01), NPRE + 1))
XL = np.log(22.0 / 30.0)
LOW_CELLS = (1, 6, 11, 16)


def ybin(absy):
    return np.clip(np.searchsorted(F.Y3, absy, side="right") - 1, 0, 2)


def bins(d):
    ilo = np.clip(np.searchsorted(E_LO, d["mu_lo"], side="right") - 1, 0, NLO - 1)
    ihi = np.clip(np.searchsorted(E_HI, d["mu_hi"], side="right") - 1, 0, NHI - 1)
    ipt = np.searchsorted(PT_EDGES, d["pt"], side="right") - 1
    return ilo, ihi, np.where((ipt < 0) | (ipt >= K), K, ipt)


def aggregate(M, b):
    """Window rows of the model, summed into cells of (pT before, |y|, softer pT, harder pT, pair pT)."""
    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25)
    m = {k: x[win] for k, x in M.items()}
    bb = b[win]
    ilo, ihi, ipt = bins(m)
    ipre = np.clip(np.searchsorted(PRE_EDGES, m["pt_pre"], side="right") - 1, 0, NPRE - 1)
    iy = ybin(m["absy_pre"])
    key = (((ipre * 3 + iy) * NLO + ilo) * NHI + ihi) * (K + 1) + ipt
    uniq, inv = np.unique(key, return_inverse=True)
    n = uniq.size
    B = np.bincount(inv, weights=bb, minlength=n)
    B2 = np.bincount(inv, weights=bb * bb, minlength=n)
    x = np.bincount(inv, weights=bb * np.log(m["pt_pre"] / 30.0), minlength=n) / B
    r = uniq
    ipt_c = r % (K + 1)
    r = r // (K + 1)
    ihi_c = r % NHI
    r = r // NHI
    ilo_c = r % NLO
    r = r // NLO
    return {"B": B, "rel2": B2 / B ** 2, "x": x, "iy": r % 3, "ilo": ilo_c, "ihi": ihi_c, "ipt": ipt_c}


def data_hists(D, keep=None):
    d = D if keep is None else {k: x[keep] for k, x in D.items()}
    ilo, ihi, ipt = bins(d)
    iy, w = ybin(d["absy"]), d["w"]
    ok = ipt < K
    i3 = (iy * NLO + ilo) * NHI + ihi
    return {"lo": np.bincount(ilo, weights=w, minlength=NLO), "hi": np.bincount(ihi, weights=w, minlength=NHI),
            "pt": np.bincount((iy * K + ipt)[ok], weights=w[ok], minlength=3 * K).reshape(3, K),
            "vpt": np.bincount((iy * K + ipt)[ok], weights=w[ok] ** 2, minlength=3 * K).reshape(3, K),
            "d3": np.bincount(i3, weights=w, minlength=3 * NLO * NHI), "v3": np.bincount(i3, weights=w * w, minlength=3 * NLO * NHI)}


def lns(par, delta, x, yb):
    s0, n0, c = par[yb, 0], par[yb, 1], par[yb, 2]
    xm = np.maximum(x, XL)
    return s0 - n0 * xm - 0.5 * c * xm * xm - (n0 + c * XL + delta) * np.minimum(x - XL, 0.0)


def fit(agg, dh, L1, H1, delta=None, start=None, n_iter=3000, tol=1e-6):
    free1 = (E_LO[1:] <= L1 + 1e-9) & (dh["lo"] > 0)
    free2 = (E_HI[1:] <= H1 + 1e-9) & (dh["hi"] > 0)
    if start is None:
        e1, e2, par, d = np.ones(NLO), np.ones(NHI), np.tile([0.0, 5.0, 1.0], (3, 1)), 0.0
    else:
        e1, e2, par, d = start["e1"].copy(), start["e2"].copy(), start["par"].copy(), start["delta"]
    free_delta = delta is None
    if not free_delta:
        d = delta
    xk = np.log(np.sqrt(PT_EDGES[1:] * PT_EDGES[:-1]) / 30.0)
    xm, mn = np.maximum(xk, XL), np.minimum(xk - XL, 0.0)
    ncol = 9 + int(free_delta)
    A = np.zeros((3 * K, ncol))
    for j in range(3):
        A[j * K:(j + 1) * K, 3 * j:3 * j + 3] = np.stack([np.ones(K), -xk, -(0.5 * xm * xm + XL * mn)], axis=1)
    if free_delta:
        A[:, 9] = np.tile(-mn, 3)
    valid = (dh["pt"] > 300.0).ravel()             # added for the "shoulder" run, where the low pair-pT bins are empty
    A = A[valid]
    wk = (dh["pt"].ravel()[valid] ** 2 / dh["vpt"].ravel()[valid])
    okc = agg["ipt"] < K
    ic = (agg["iy"] * K + agg["ipt"])[okc]
    weights = lambda: agg["B"] * np.exp(lns(par, d, agg["x"], agg["iy"])) * e1[agg["ilo"]] * e2[agg["ihi"]]
    change, it = np.inf, 0
    for it in range(1, n_iter + 1):
        u1 = np.ones(NLO)
        u1[free1] = dh["lo"][free1] / np.bincount(agg["ilo"], weights=weights(), minlength=NLO)[free1]
        e1 *= u1
        u2 = np.ones(NHI)
        u2[free2] = dh["hi"][free2] / np.bincount(agg["ihi"], weights=weights(), minlength=NHI)[free2]
        e2 *= u2
        mpt = np.bincount(ic, weights=weights()[okc], minlength=3 * K)
        r = np.log(dh["pt"].ravel()[valid] / mpt[valid])
        step = np.linalg.solve(A.T @ (A * wk[:, None]), A.T @ (wk * r))
        par += 0.7 * step[:9].reshape(3, 3)
        if free_delta:
            d += 0.7 * step[9]
        change = max(np.abs(np.log(u1)).max(), np.abs(np.log(u2)).max(), np.abs(step).max())
        if change < tol:
            break
    W = weights()
    i3 = (agg["iy"] * NLO + agg["ilo"]) * NHI + agg["ihi"]
    m3 = np.bincount(i3, weights=W, minlength=3 * NLO * NHI)
    mv3 = np.bincount(i3, weights=W * W * agg["rel2"], minlength=3 * NLO * NHI)
    sel = dh["d3"] >= 100.0
    chi2 = float(np.sum((dh["d3"][sel] - m3[sel]) ** 2 / (dh["v3"][sel] + mv3[sel])))
    return {"e1": e1, "e2": e2, "par": par, "delta": float(d), "chi2": chi2, "bins": int(sel.sum()),
            "parameters": int(free1.sum() + free2.sum() + ncol), "iterations": it, "last_change": float(change),
            "free1": free1, "free2": free2}


def fit_with_error(agg, dh, L1, H1):
    best = fit(agg, dh, L1, H1)
    lo = fit(agg, dh, L1, H1, delta=best["delta"] - 0.5, start=best)
    hi = fit(agg, dh, L1, H1, delta=best["delta"] + 0.5, start=best)
    curv = lo["chi2"] + hi["chi2"] - 2.0 * best["chi2"]
    best["delta_error"] = float(0.5 * np.sqrt(2.0 / curv)) if curv > 0 else float("nan")
    best["chi2_at_minus_0p5_and_plus_0p5"] = [lo["chi2"], hi["chi2"]]
    return best


def describe(name, r):
    ndf = r["bins"] - r["parameters"]
    print(" %s: delta %+.3f +- %.3f ; chi2 %.0f / %d = %.2f (at -0.5: %.0f, at +0.5: %.0f) ; %d iterations, last change %.1e" % (
        name, r["delta"], r["delta_error"], r["chi2"], ndf, r["chi2"] / ndf, r["chi2_at_minus_0p5_and_plus_0p5"][0],
        r["chi2_at_minus_0p5_and_plus_0p5"][1], r["iterations"], r["last_change"]))
    print("    index at 22 GeV (three |y| bins): " + " ".join("%.2f" % x for x in r["par"][:, 1] + r["par"][:, 2] * XL)
          + " ; curvature: " + " ".join("%.2f" % x for x in r["par"][:, 2]))
    print("    e1, softer muon bins up to %g: " % E_LO[1:][r["free1"]].max() + " ".join("%.3f" % x for x in r["e1"][r["free1"]]))
    print("    e2, harder muon bins up to %g: " % E_HI[1:][r["free2"]].max() + " ".join("%.3f" % x for x in r["e2"][r["free2"]]))
    return {"delta": q(r["delta"]), "delta_error": q(r["delta_error"], 3), "chi2": q(r["chi2"], 6), "ndf": ndf,
            "chi2_at_minus_0p5_and_plus_0p5": [q(x, 6) for x in r["chi2_at_minus_0p5_and_plus_0p5"]],
            "iterations": r["iterations"], "last_change": q(r["last_change"], 2),
            "index_at_22": [q(x) for x in r["par"][:, 1] + r["par"][:, 2] * XL], "curvature": [q(x) for x in r["par"][:, 2]],
            "e1_free_bins": [q(x) for x in r["e1"][r["free1"]]], "e2_free_bins": [q(x) for x in r["e2"][r["free2"]]]}


def row_weights(M, b, r, delta=None):
    d = r["delta"] if delta is None else delta
    return b * np.exp(lns(r["par"], d, np.log(M["pt_pre"] / 30.0), ybin(M["absy_pre"])))


def trigger_d(mu_lo, mu_hi, pt):
    t = lambda z: 0.5 * (1.0 + np.tanh(z))
    main = t((mu_lo - 8.0) / 0.12) * t((mu_hi - 13.0) / 0.15)
    return main + (1.0 - main) * 0.03 * pt / 15.0


def trigger_e(mu_lo, mu_hi, pt):
    both_below = (mu_lo < 8.0) & (mu_hi < 13.0)
    return F.trigger(mu_lo, mu_hi, "a") * np.where(both_below, (pt / 21.0) ** 2, 1.0)


def cells_line(name, d):
    print("    %-34s low-pT cells: " % name + " ".join("%+.3f" % d[c] for c in LOW_CELLS) + " ; largest of the other eight: %+.3f" % max(
        (d[c] for c in d if c not in LOW_CELLS), key=abs))
    return {str(c): q(v, 3) for c, v in d.items()}


def run_ka(folder):
    A, B = G.load_gun(folder, "A"), G.load_gun(folder, "B")
    bA, bB = F.base_weight(A["pt_pre"]), F.base_weight(B["pt_pre"])
    agg = aggregate(A, bA)
    print("model cells after summing: %d" % agg["B"].size)
    res = {}
    for world, lns_t, trig in (("truth_a_product", F.lns_true, "a"), ("truth_c_product", G.lns_true_c, "a"), ("truth_a_not_a_product", F.lns_true, "d"),
                               ("truth_a_product_fails_only_where_both_are_below", F.lns_true, "e")):
        print("\n================ known answer: %s ================" % world)
        s_b = bB * np.exp(lns_t(B["pt_pre"], B["absy_pre"]))
        eff = {"a": lambda: F.trigger(B["mu_lo"], B["mu_hi"], "a"), "d": lambda: trigger_d(B["mu_lo"], B["mu_hi"], B["pt"]),
               "e": lambda: trigger_e(B["mu_lo"], B["mu_hi"], B["pt"])}[trig]()
        wb = s_b * eff
        winb = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
        D = {k: x[winb] for k, x in B.items()}
        D["w"] = wb[winb]
        dh = data_hists(D)
        r = fit_with_error(agg, dh, 10.0, 15.0)
        out = describe("anchor (10, 15)", r)
        if trig == "a":
            t = lambda z: 0.5 * (1.0 + np.tanh(z))
            ilo, ihi, _ = bins(D)
            t1 = 0.05 + 0.95 * t((D["mu_lo"] - 8.0) / 0.12)
            t2 = 0.15 + 0.85 * t((D["mu_hi"] - 13.0) / 0.15)
            true1 = np.bincount(ilo, weights=D["w"], minlength=NLO) / np.bincount(ilo, weights=D["w"] / t1, minlength=NLO)
            true2 = np.bincount(ihi, weights=D["w"], minlength=NHI) / np.bincount(ihi, weights=D["w"] / t2, minlength=NHI)
            print("    true e1 in the same bins:       " + " ".join("%.3f" % x for x in true1[r["free1"]]))
            print("    true e2 in the same bins:       " + " ".join("%.3f" % x for x in true2[r["free2"]]))
            out["true_e1_free_bins"], out["true_e2_free_bins"] = [q(x) for x in true1[r["free1"]]], [q(x) for x in true2[r["free2"]]]
        step4 = F.Step4(D, A)
        w_ref, _ = step4(bA * np.exp(lns_t(A["pt_pre"], A["absy_pre"])))
        w3, _ = step4(row_weights(A, bA, r))
        spec2, _ = G.fit_quad(D, A, bA, 10.0, 15.0, F.Y3)
        print("   mean mass minus 'true spectrum + step 4' (MeV):")
        out["cells_attempt_3"] = cells_line("attempt 3 (delta fitted)", G.per_cell(A, w3, w_ref))
        for mode in ("freeze", "continue"):
            w2, _ = step4(bA * np.exp(spec2.with_mode(mode).lns(A["pt_pre"], A["absy_pre"])))
            out["cells_attempt_2_" + mode] = cells_line("attempt 2, %s" % mode, G.per_cell(A, w2, w_ref))
        out["all_pairs_attempt_3_minus_reference"] = q(F.paired(A, w3, w_ref)[0], 3)
        print("    all pairs, attempt 3 minus reference: %+.4f" % F.paired(A, w3, w_ref)[0])
        res[world] = out
    with open(os.path.join(HERE, "spectrum_fit3_ka.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def run_data(folder):
    A, B = G.load_gun(folder, "A"), G.load_gun(folder, "B")
    M = {k: np.concatenate([A[k], B[k]]) for k in A}
    b = F.base_weight(M["pt_pre"], copies=2)
    agg = aggregate(M, b)
    D = P2.load_data()
    dh = data_hists(D)
    print("model cells after summing: %d ; data signal %.0f" % (agg["B"].size, D["w"].sum()))
    res, fits = {}, {}
    for (L1, H1) in ((9.0, 14.0), (10.0, 15.0), (11.0, 16.0)):
        fits[(L1, H1)] = fit_with_error(agg, dh, L1, H1)
        res["anchor_%g_%g" % (L1, H1)] = describe("anchor (%g, %g)" % (L1, H1), fits[(L1, H1)])
    for h in (0, 1):
        r = fit_with_error(agg, data_hists(D, D["half"] == h), 10.0, 15.0)
        res["anchor_10_15_half_%d" % h] = describe("anchor (10, 15), half %d of the data" % h, r)
    step4 = F.Step4(D, M)
    spec2, _ = G.fit_quad(D, M, b, 10.0, 15.0, F.Y3)
    w_ref, _ = step4(b * np.exp(spec2.with_mode("freeze").lns(M["pt_pre"], M["absy_pre"])))
    print("\n mean mass minus attempt 2 with anchor (10, 15), freeze (MeV):")
    for key, r in fits.items():
        w, _ = step4(row_weights(M, b, r))
        res["anchor_%g_%g" % key]["cells_minus_attempt_2_freeze"] = cells_line("attempt 3, anchor (%g, %g)" % key, G.per_cell(M, w, w_ref))
        res["anchor_%g_%g" % key]["all_pairs_minus_attempt_2_freeze"] = q(F.paired(M, w, w_ref)[0], 3)
        print("       all pairs: %+.4f" % F.paired(M, w, w_ref)[0])
    r = fits[(10.0, 15.0)]
    for dd in (-1.0, 1.0):
        w, _ = step4(row_weights(M, b, r, r["delta"] + dd))
        res["delta_shifted_%+g" % dd] = cells_line("anchor (10, 15), delta %+g" % dd, G.per_cell(M, w, w_ref))
    w2c, _ = step4(b * np.exp(spec2.with_mode("continue").lns(M["pt_pre"], M["absy_pre"])))
    res["attempt_2_continue"] = cells_line("attempt 2, continue", G.per_cell(M, w2c, w_ref))
    with open(os.path.join(HERE, "spectrum_fit3_data.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def run_shoulder(folder):
    """Added after the run on the data (00:14).  There the product form failed outright (chi2/ndf about 150, delta
    +13, the same signature as world d), and the efficiencies just below the anchor stayed well below 1 wherever
    the anchor was put.  Question: is that the pairs below the steps dragging the fit, or is the efficiency really
    still rising above the steps?  Here the pairs below the steps are left out (softer >= 8.5 and harder >= 13.5
    only), delta is fixed to 0 (nothing below about 21.5 GeV is left to fix it), and the anchor is moved up.
    Written before looking:
     S1  data: chi2/ndf below 5 for the anchor (10, 15).
     S2  data: every fitted efficiency between 0.85 and 1.02; with the anchor at (13, 18) the last free bin on each
         side is within 3% of 1.
     S3  data: index at 30 GeV within 0.15 of attempt 2's (5.0, 4.9, 5.3) for the anchor (10, 15).
     S4  known answer with the slow rise (trigger b): fitted e1 between 0.90 and 0.99 and rising with pT.
    """
    A, B = G.load_gun(folder, "A"), G.load_gun(folder, "B")
    bA, bB = F.base_weight(A["pt_pre"]), F.base_weight(B["pt_pre"])

    def cut(agg):
        m = (E_LO[agg["ilo"]] >= 8.5 - 1e-9) & (E_HI[agg["ihi"]] >= 13.5 - 1e-9)
        return {k: v[m] for k, v in agg.items()}

    res = {}
    print("================ known answer: truth a, trigger b (10% slow rise above the steps) ================")
    wb = bB * np.exp(F.lns_true(B["pt_pre"], B["absy_pre"])) * F.trigger(B["mu_lo"], B["mu_hi"], "b")
    winb = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
    Dk = {k: x[winb] for k, x in B.items()}
    Dk["w"] = wb[winb]
    agg = cut(aggregate(A, bA))
    keep = (Dk["mu_lo"] >= 8.5) & (Dk["mu_hi"] >= 13.5)
    for (L1, H1) in ((10.0, 15.0), (12.0, 17.0)):
        r = fit(agg, data_hists(Dk, keep), L1, H1, delta=0.0)
        r["delta_error"], r["chi2_at_minus_0p5_and_plus_0p5"] = float("nan"), [float("nan"), float("nan")]
        res["known_answer_anchor_%g_%g" % (L1, H1)] = describe("anchor (%g, %g)" % (L1, H1), r)
        print("    index at 30 GeV: " + " ".join("%.2f" % x for x in r["par"][:, 1]) + "  (truth 4.47 4.65 4.92)")
    print("    true slow rise, softer muon at 8.75, 9.25, 9.75, 12, 20: " + " ".join("%.3f" % (1 - 0.10 * np.exp(-(x - 8.0) / 4.0)) for x in (8.75, 9.25, 9.75, 12.0, 20.0)))
    print("    true slow rise, harder muon at 13.75, 14.5, 17, 25: " + " ".join("%.3f" % (1 - 0.10 * np.exp(-(x - 13.0) / 6.0)) for x in (13.75, 14.5, 17.0, 25.0)))
    print("\n================ data, pairs below the steps left out ================")
    M = {k: np.concatenate([A[k], B[k]]) for k in A}
    b = F.base_weight(M["pt_pre"], copies=2)
    agg = cut(aggregate(M, b))
    D = P2.load_data()
    keep = (D["mu_lo"] >= 8.5) & (D["mu_hi"] >= 13.5)
    print("share of the data signal kept: %.3f" % (D["w"][keep].sum() / D["w"].sum()))
    dh = data_hists(D, keep)
    for (L1, H1) in ((10.0, 15.0), (11.0, 16.0), (12.0, 17.0), (13.0, 18.0), (14.0, 20.0)):
        r = fit(agg, dh, L1, H1, delta=0.0)
        r["delta_error"], r["chi2_at_minus_0p5_and_plus_0p5"] = float("nan"), [float("nan"), float("nan")]
        res["data_anchor_%g_%g" % (L1, H1)] = describe("anchor (%g, %g)" % (L1, H1), r)
        print("    index at 30 GeV: " + " ".join("%.2f" % x for x in r["par"][:, 1]) + " ; at 50 GeV: " + " ".join(
            "%.2f" % x for x in r["par"][:, 1] + r["par"][:, 2] * np.log(50.0 / 30.0)))
        res["data_anchor_%g_%g" % (L1, H1)]["index_at_30"] = [q(x) for x in r["par"][:, 1]]
    with open(os.path.join(HERE, "spectrum_fit3_shoulder.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"ka": run_ka, "data": run_data, "shoulder": run_shoulder}[sys.argv[1]](sys.argv[2])

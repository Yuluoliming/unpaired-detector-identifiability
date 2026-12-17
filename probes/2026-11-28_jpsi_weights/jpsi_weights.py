# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): the weights of the J/psi model sample JPG2, made with the method that
passed the known answer with a 17 GeV step (probes/2026-11-27_jpsi_spectrum_from_data, "3b").

Per row of the sample:   w = b x S x T
  b  = (pT before the decay / 30 GeV)^4 : undoes the generated spectrum pT^-4 (only the part from 20 GeV is used;
       a pair above the trigger steps needs a J/psi above about 20.5 GeV).
  S  = exp(s0 - n0 x - c x^2 / 2), x = ln(pT before the decay / 30 GeV), one (s0, n0, c) per |y| bin
       [0, 0.6), [0.6, 1.2), [1.2, 2.4): the spectrum before radiation, fitted to the data's signal counts in
       (softer muon pT), (harder muon pT), (pair pT, |y|), pairs above the steps only (softer >= 8.5, harder >=
       13.5 GeV), together with an efficiency e1(softer) x e2(harder) that is 1 above the anchor (14, 20).
  T  = data signal / model, in bins of (softer muon pT, harder muon pT, |y|), for softer >= 8 and harder >= 13:
       takes up the trigger and whatever the product form leaves ("step 4" of the earlier probes).
Rows with the softer muon below 8 or the harder below 13 GeV get no weight (decision of 2026-11-28).
The mass is in none of the three factors.  The data's background is taken off with the two sidebands (-0.75).

The four checks written down on 2026-11-24, as far as they can be done now:
 1  size of the weights, effective number of pairs per cell against the data's signal;
 2  share of the data where the sample has nothing; share of the sample's weight close to its lower edge;
 3  closure in quantities not used in the weights (decay angle, pair pT, opening angle, ...), and the same with
    the weights made from one half of the data and compared with the other;
 4  the whole chain on a pseudo-data set with a known spectrum and trigger (30 other files of JPG2).

Written before looking (2026-11-28, 04:35):
 W1  index at 30 GeV between 5.2 and 5.8 in each |y| bin (the small sample gave 5.4 to 5.5).  Probability 0.7.
 W2  the two halves of the data: index at 30 GeV within 0.15 of each other in each |y| bin.  Probability 0.7.
 W3  effective pairs of the model at least 4 times the data's signal in every cell that has data.  Probability 0.7.
 W4  data in bins without model below 1e-4; weight of rows with a J/psi below 21 GeV below 1e-3.  Probability 0.7.
 W5  decay angle: model over data within 3% for |cos| < 0.5.  Probability 0.5 (the gun decays isotropically).
 W6  known answer: index at 30 within 0.15 and at 50 within 0.10 of the truth; mean mass of all pairs within
     0.005 MeV and of every cell within 0.012 MeV of the reference.  Probability 0.8.
 W7  sideband amount times 0.955 (what the parabola says): index at 30 moves by less than 0.05, the mean mass
     of all pairs by less than 0.003 MeV.  Probability 0.6.

FIRST RUN (04:33 to 04:37; jpsi_weights_stdout_first_run.txt): W1 wrong at the margin (5.49, 5.46, 5.81), W2 to W7
right.  Check 3 does not close in the opening angle in phi (model over data from 0.94 to 1.07 across 0 to 0.3 rad)
and in |eta| of the harder muon.  Added before the second run: a variant with one more factor in those two, to
see what it does to the mass; the main weights are unchanged.

usage: python -B jpsi_weights.py
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-27_jpsi_spectrum_from_data"))
import spectrum_fit as F  # noqa: E402
import spectrum_fit2 as G  # noqa: E402
import spectrum_fit3 as H  # noqa: E402
import step_table as T  # noqa: E402

P1, P2, q = F.P1, F.P2, F.q
DATA = "D:/otus_program_data/JPG2"
CACHE = "D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28"
KIN = ("pt", "absy", "cos", "mu_lo", "mu_hi", "pbar", "dphi", "abs_eta_hi")
MU = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
CELLS = tuple(int(c) for c in P1.ONIA)


def load(files, tag):
    """Rows of the given files in the twelve cells, mass 2.60 to 3.55, softer muon >= 7.5, harder >= 12.5 GeV."""
    cache = os.path.join(CACHE, tag + ".npz")
    if not os.path.exists(cache):
        os.makedirs(CACHE, exist_ok=True)
        out = {}
        for p in files:
            a = np.fromfile(p, dtype=np.float32).reshape(-1, 16)
            lo, hi = np.minimum(a[:, 3], a[:, 7]), np.maximum(a[:, 3], a[:, 7])
            a = a[(a[:, 0] >= 2.60) & (a[:, 0] < 3.55) & (lo >= 7.5) & (hi >= 12.5)].astype(np.float64)
            v = {k: a[:, i] for i, k in enumerate(F.COLS16)}
            v["q1"], v["q2"] = -v["q1"], -v["q2"]            # the files hold the sign of the PDG code
            d = P1.derived(v)
            ok = np.isin(d["cell"], P1.ONIA)
            keep = {k: d[k] for k in KIN}
            keep.update({"mass": v["m"], "pt_pre": v["pt_onium"], "absy_pre": np.abs(v["y_onium"]), "cell": d["cell"]})
            keep.update({k: v[k] for k in MU})
            for k, x in keep.items():
                out.setdefault(k, []).append(x[ok].astype(np.int16 if k == "cell" else np.float32))
        np.savez(cache, **{k: np.concatenate(x) for k, x in out.items()})
    with np.load(cache) as z:
        return {k: (z[k].astype(np.int64) if k == "cell" else z[k] if k in MU else z[k].astype(np.float64)) for k in z.files}


def sub(d, m):
    return {k: x[m] for k, x in d.items()}


def above(d):
    return (d["mu_lo"] >= 8.0) & (d["mu_hi"] >= 13.0)


def chain(D, M, b, agg):
    """Fit of the spectrum, then step 4.  Returns the fit, the final weights of the rows above the steps (zero
    elsewhere), the share of the data without model, and the table of step 4."""
    r = H.fit(agg, H.data_hists(D, (D["mu_lo"] >= 8.5) & (D["mu_hi"] >= 13.5)), 14.0, 20.0, delta=0.0)
    m8 = above(M)
    M8 = sub(M, m8)
    step4 = F.Step4(sub(D, above(D)), M8)
    w8, lost = step4(H.row_weights(M8, b[m8], r))
    w = np.zeros(M["mass"].size)
    w[m8] = w8
    return r, w, lost, step4


def index(r):
    return r["par"][:, 1], r["par"][:, 1] + r["par"][:, 2] * np.log(50.0 / 30.0)


def describe(name, r):
    i30, i50 = index(r)
    ndf = r["bins"] - r["parameters"]
    print(" %s: chi2 %.0f / %d = %.2f ; index at 30: %s ; at 50: %s ; %d iterations" % (
        name, r["chi2"], ndf, r["chi2"] / ndf, " ".join("%.2f" % x for x in i30), " ".join("%.2f" % x for x in i50), r["iterations"]))
    print("    e2 by upper edge: " + " ".join("%g:%.3f" % (a, e) for a, e in zip(H.E_HI[1:][r["free2"]], r["e2"][r["free2"]])))
    print("    e1 by upper edge: " + " ".join("%g:%.3f" % (a, e) for a, e in zip(H.E_LO[1:][r["free1"]], r["e1"][r["free1"]])))
    return {"chi2": q(r["chi2"], 6), "ndf": ndf, "index_at_30": [q(x) for x in i30], "index_at_50": [q(x) for x in i50],
            "e2_by_upper_edge": {str(a): q(e) for a, e in zip(H.E_HI[1:][r["free2"]], r["e2"][r["free2"]])},
            "e1_by_upper_edge": {str(a): q(e) for a, e in zip(H.E_LO[1:][r["free1"]], r["e1"][r["free1"]])}}


def closure(D, M, w, variables):
    """Model over data, both normalised, in the bins of P2.CHECK; chi2 over the bins with at least 400 signal pairs."""
    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25) & (w > 0)
    d8 = above(D)
    out = {}
    for k in variables:
        e = np.asarray(P2.CHECK[k], dtype=np.float64)
        hd, vd = np.histogram(D[k][d8], bins=e, weights=D["w"][d8])[0], np.histogram(D[k][d8], bins=e, weights=D["w"][d8] ** 2)[0]
        hm, vm = np.histogram(M[k][win], bins=e, weights=w[win])[0], np.histogram(M[k][win], bins=e, weights=w[win] ** 2)[0]
        s = hd.sum() / hm.sum()
        ok = hd >= 400.0
        ratio = np.where(ok, hm * s / np.where(ok, hd, 1.0), np.nan)
        chi2 = float(np.sum((hm * s - hd)[ok] ** 2 / (vd + vm * s * s)[ok]))
        out[k] = {"lower_edges": [q(x) for x in e[:-1][ok]], "model_over_data": [q(x) for x in ratio[ok]], "chi2": q(chi2), "bins": int(ok.sum())}
    return out


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(DATA, "hi_*.bin")))
    assert len(files) == 200
    M, B = load(files[:100], "model_hi_000_100"), load(files[100:130], "pseudo_hi_100_130")
    b, bB = (M["pt_pre"] / 30.0) ** 4, (B["pt_pre"] / 30.0) ** 4
    D = P2.load_data()
    d8 = above(D)
    print("loaded in %.0f s: model rows %d (above the steps %d), pseudo-data rows %d ; data signal %.0f, above the steps %.0f (%.4f)" % (
        time.time() - t0, M["mass"].size, int(above(M).sum()), B["mass"].size, D["w"].sum(), D["w"][d8].sum(), D["w"][d8].sum() / D["w"].sum()))
    agg_all = H.aggregate(M, b)
    kc = (H.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (H.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    agg = {k: v[kc] for k, v in agg_all.items()}
    res = {"files_model": 100, "files_pseudo_data": 30, "rows_model": int(M["mass"].size), "data_signal": q(D["w"].sum(), 8),
           "data_signal_above_the_steps": q(D["w"][d8].sum(), 8)}

    print("\n=== the data ===")
    r, w, lost, step4 = chain(D, M, b, agg)
    res["fit"] = describe("all data", r)
    res["halves"] = {}
    chains = {}
    for h in (0, 1):
        chains[h] = chain(sub(D, D["half"] == h), M, b, agg)
        res["halves"][str(h)] = describe("half %d" % h, chains[h][0])
    D2 = dict(D)
    D2["w"] = np.where(D["w"] < 0, 0.955 * D["w"], D["w"])
    r2, w2, _, _ = chain(D2, M, b, agg)
    res["sideband_amount_times_0p955"] = describe("sidebands x 0.955", r2)
    pm = F.paired(M, w2, w)
    res["sideband_amount_times_0p955"]["mean_mass_all_pairs_MeV"] = [q(pm[0], 3), q(pm[1], 2)]
    print("    mean mass, sidebands x 0.955 minus main: %+.4f ± %.4f MeV" % (pm[0], pm[1]))
    m8 = above(M)
    w_gen, _ = step4(np.ones(int(m8.sum())))
    w_nostep4 = np.zeros(M["mass"].size)
    w_nostep4[m8] = H.row_weights(sub(M, m8), b[m8], r)
    wg = np.zeros(M["mass"].size)
    wg[m8] = w_gen
    for name, other in (("rows as generated (pT^-4) + step 4", wg), ("spectrum without step 4", w_nostep4), ("half 0", chains[0][1]), ("half 1", chains[1][1])):
        pm = F.paired(M, other, w)
        cells = {k: v for k, v in G.per_cell(M, other, w).items() if np.isfinite(v)}
        res.setdefault("mean_mass_minus_main_MeV", {})[name] = {"all_pairs": [q(pm[0], 3), q(pm[1], 2)], "cells": {str(k): q(v, 3) for k, v in cells.items()}}
        print("    mean mass, %s minus main: %+.4f ± %.4f MeV ; cells %s" % (name, pm[0], pm[1], " ".join("%d:%+.3f" % (k, v) for k, v in sorted(cells.items()))))

    print("\n=== check 1: size of the weights, effective pairs per cell ===")
    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25) & (w > 0)
    ww = w[win] / w[win].mean()
    res["check_1"] = {"weight_quantiles_0.001_0.01_0.5_0.99_0.999_max_over_mean": [q(x) for x in np.quantile(ww, [0.001, 0.01, 0.5, 0.99, 0.999])] + [q(ww.max())],
                      "effective_share": q(ww.sum() ** 2 / (ww * ww).sum() / ww.size), "cells": {}}
    print(" weights over their mean: 0.1%% %.3f, 1%% %.3f, median %.3f, 99%% %.3f, 99.9%% %.3f, max %.1f ; effective share %.3f" % (
        *np.quantile(ww, [0.001, 0.01, 0.5, 0.99, 0.999]), ww.max(), res["check_1"]["effective_share"]))
    for c in CELLS:
        k = win & (M["cell"] == c)
        sig = float(D["w"][d8 & (D["cell"] == c)].sum())
        neff = float(w[k].sum() ** 2 / (w[k] ** 2).sum()) if k.any() else 0.0
        res["check_1"]["cells"][str(c)] = {"data_signal": q(sig, 7), "model_rows": int(k.sum()), "model_effective": q(neff, 7), "effective_over_data": q(neff / sig) if sig > 0 else None}
        print("   cell %2d: data signal %9.0f ; model rows %9d, effective %10.0f ; effective / data %s" % (c, sig, int(k.sum()), neff, ("%.1f" % (neff / sig)) if sig > 100 else "-"))

    print("\n=== check 2: coverage ===")
    low = win & (M["pt_pre"] < 21.0)
    res["check_2"] = {"data_share_in_bins_without_model": q(lost, 3), "weight_share_of_rows_with_jpsi_below_21": q(w[low].sum() / w[win].sum(), 3),
                      "weight_share_below_20p5": q(w[win & (M["pt_pre"] < 20.5)].sum() / w[win].sum(), 3), "smallest_jpsi_pt_with_weight": q(M["pt_pre"][win].min(), 5)}
    print(" " + json.dumps(res["check_2"]))
    lo_files = sorted(glob.glob(os.path.join(DATA, "lo_*.bin")))[:10]
    L = load(lo_files, "lo_000_010")
    l8 = above(L) & (L["mass"] >= 2.95) & (L["mass"] < 3.25)
    wl = np.zeros(L["mass"].size)
    wl[l8] = H.row_weights(sub(L, l8), ((L["pt_pre"] / 30.0) ** 4)[l8], r)
    below20 = l8 & (L["pt_pre"] < 20.0)
    res["check_2"]["from_10_files_that_start_at_9_GeV"] = {"rows_above_the_steps": int(l8.sum()), "of_those_with_jpsi_below_20": int(below20.sum()),
                                                           "weight_share_below_20_before_step_4": q(wl[below20].sum() / wl[l8].sum(), 3) if l8.any() else None}
    print(" from 10 files that start at 9 GeV: " + json.dumps(res["check_2"]["from_10_files_that_start_at_9_GeV"]))

    print("\n=== check 3: closure in quantities not used in the weights ===")
    var = ("cos", "pt", "dphi", "pbar", "abs_eta_hi", "mu_lo", "mu_hi")
    res["check_3"] = {"all_data": closure(D, M, w, var), "weights_from_half_0_against_half_1": closure(sub(D, D["half"] == 1), M, chains[0][1], var),
                      "weights_from_half_0_against_half_0": closure(sub(D, D["half"] == 0), M, chains[0][1], var)}
    for name, c in res["check_3"].items():
        print(" %s: chi2 / bins  " % name + "  ".join("%s %.0f/%d" % (k, v["chi2"], v["bins"]) for k, v in c.items()))
    c = res["check_3"]["all_data"]["cos"]
    print("   decay angle, model over data by lower edge: " + " ".join("%+.1f:%.3f" % (a, x) for a, x in zip(c["lower_edges"], c["model_over_data"])))
    c = res["check_3"]["all_data"]["pt"]
    print("   pair pT, model over data by lower edge: " + " ".join("%g:%.3f" % (a, x) for a, x in zip(c["lower_edges"], c["model_over_data"])))

    # a variant for the size of what check 3 leaves: one more factor, data / model in (opening angle in phi, |eta| of the harder muon)
    e_d, e_h = np.asarray(P2.CHECK["dphi"], dtype=np.float64), np.asarray(P2.CHECK["abs_eta_hi"], dtype=np.float64)
    i2 = lambda d: np.clip(np.searchsorted(e_d, d["dphi"], side="right") - 1, 0, len(e_d) - 2) * (len(e_h) - 1) + np.clip(
        np.searchsorted(e_h, d["abs_eta_hi"], side="right") - 1, 0, len(e_h) - 2)
    nb2 = (len(e_d) - 1) * (len(e_h) - 1)
    hd2 = np.bincount(i2(D)[d8], weights=D["w"][d8], minlength=nb2)
    hm2 = np.bincount(i2(M)[win], weights=w[win], minlength=nb2)
    okv = (hd2 >= 100.0) & (hm2 > 0)
    variant = np.where(okv, hd2 / np.where(okv, hm2, 1.0) * (hm2[okv].sum() / hd2[okv].sum()), 1.0)
    wv = w * variant[i2(M)]
    pm = F.paired(M, wv, w)
    cells = {k: v for k, v in G.per_cell(M, wv, w).items() if np.isfinite(v)}
    res["variant_opening_angle_and_eta"] = {"factor_min_max": [q(variant[okv].min()), q(variant[okv].max())], "bins_used": int(okv.sum()),
                                            "data_share_in_bins_used": q(hd2[okv].sum() / hd2.sum()),
                                            "mean_mass_generator_level_all_pairs_MeV": [q(pm[0], 3), q(pm[1], 2)], "cells_MeV": {str(k): q(v, 3) for k, v in cells.items()},
                                            "closure_after": closure(D, M, wv, var)}
    print(" variant (one more factor in opening angle x |eta| of the harder muon): factor %.3f to %.3f in %d bins holding %.4f of the data" % (
        variant[okv].min(), variant[okv].max(), int(okv.sum()), hd2[okv].sum() / hd2.sum()))
    print("    generator-level mean mass, variant minus main: %+.4f +- %.4f MeV ; cells %s" % (pm[0], pm[1], " ".join("%d:%+.3f" % (k, v) for k, v in sorted(cells.items()))))
    print("    closure after: " + "  ".join("%s %.0f/%d" % (k, v["chi2"], v["bins"]) for k, v in res["variant_opening_angle_and_eta"]["closure_after"].items()))

    print("\n=== check 4: known answer on JPG2 (pseudo-data from 30 other files; trigger with the 17 GeV step) ===")
    wb = bB * np.exp(F.lns_true(B["pt_pre"], B["absy_pre"])) * T.trigger_paths(B["mu_lo"], B["mu_hi"])
    winB = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
    Dk = sub(B, winB)
    Dk["w"] = wb[winB] * (D["w"][d8].sum() / wb[winB & above(B)].sum())
    rk, wk, lostk, step4k = chain(Dk, M, b, agg)
    res["check_4"] = describe("pseudo-data", rk)
    w_ref8, _ = step4k(b[m8] * np.exp(F.lns_true(M["pt_pre"][m8], M["absy_pre"][m8])))
    w_ref = np.zeros(M["mass"].size)
    w_ref[m8] = w_ref8
    pm = F.paired(M, wk, w_ref)
    cells = {k: v for k, v in G.per_cell(M, wk, w_ref).items() if np.isfinite(v)}
    res["check_4"].update({"truth_index_at_30": [4.47, 4.65, 4.92], "truth_index_at_50": [5.42, 5.60, 5.87], "mean_mass_all_pairs_MeV": [q(pm[0], 3), q(pm[1], 2)],
                           "mean_mass_cells_MeV": {str(k): q(v, 3) for k, v in cells.items()}, "pseudo_data_share_without_model": q(lostk, 3)})
    print("    truth: index at 30: 4.47 4.65 4.92 ; at 50: 5.42 5.60 5.87")
    print("    mean mass minus the true-spectrum reference: all pairs %+.4f ± %.4f MeV ; cells %s" % (pm[0], pm[1], " ".join("%d:%+.3f" % (k, v) for k, v in sorted(cells.items()))))

    # the recipe: everything needed to give a row its weight
    mw = np.bincount(step4.idx_m[step4.win], weights=H.row_weights(sub(M, m8), b[m8], r)[step4.win], minlength=step4.nb)
    table = np.divide(step4.tgt, mw, out=np.zeros(step4.nb), where=mw > 0)
    np.savez(os.path.join(HERE, "jpsi_weight_recipe.npz"), par=r["par"], e1=r["e1"], e2=r["e2"], y_edges=F.Y3, x_low=H.XL, step4_table=table,
             step4_edges_mu_lo=np.asarray(F.S3[0][1], dtype=np.float64), step4_edges_mu_hi=np.asarray(F.S3[1][1], dtype=np.float64),
             step4_edges_absy=np.asarray(F.S3[2][1], dtype=np.float64), base_power=4.0, base_pt=30.0, steps=np.array([8.0, 13.0]),
             check_weights_first_rows=w[:200000],
             variant_table=variant, variant_edges_dphi=e_d, variant_edges_abs_eta_hi=e_h)      # for jpsi_weight.py: the recipe must give these back
    res["seconds"] = q(time.time() - t0, 3)
    with open(os.path.join(HERE, "jpsi_weights.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\ndone in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

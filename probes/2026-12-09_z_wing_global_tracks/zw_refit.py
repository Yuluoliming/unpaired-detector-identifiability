# -*- coding: utf-8 -*-
"""The Z's excess at 97-101 GeV, taken apart: muon population, top-like pairs, what is left  (probe; CPU)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.

zw_global.py restricted the opposite-sign pairs to two global tracks and kept the layer's same-sign template (all
pairs): the excess in cells 4 + 9 fell from 2,057 +- 266 to 1,208 +- 252 pairs and the template's coefficient k0 from
1.59 to 1.00, so the template no longer meant the same thing.  Here both signs come from one extraction
(zw_extract.py: opposite and same sign, global-track flag, impact parameter, isolation, missing transverse momentum)
and every selection is applied to both signs alike.

Selections of the data ("variants"), each applied to opposite and same sign
  A   all pairs (the record)
  G   both muons have a global track (dxy > -900)
  P   both muons have a global track and |dxy| < 0.05 cm: the data's analogue of the population the kernel was learned
      from (caliber B' = DeltaR(reco, gen) < 0.01 and |dxy| < 0.05 cm; DeltaR needs the generator and has no analogue)
  PI  P and both muons isolated (pfRelIso04 < 0.25)             diagnostic: removes muons inside jets
  PM  P and missing transverse momentum < 40 GeV                diagnostic: removes most pairs with neutrinos
The model is the stored one (rn_z_shape.npz, hist_zh: the twelve-parameter model at c = s = 0, weights A x T x U).  It
is NOT reweighted for the efficiency of a selection: only the mass shape inside a cell enters, N is free per cell.
The fit is rn_z_shape.py's (N, k0, k1 per cell over 60 bins of 1 GeV), through zw_global.analyse.

Top-like pairs (opposite-sign pairs with neutrinos: top pairs, WW, single top + W).  Two estimates
  simulation  TTbar.root (record 12354) through the same extraction, normalised through the Drell-Yan peak:
              per simulated top pair  (225.2 pb / 6,423,106) / (3503.7 pb / 30,458,871)  simulated Drell-Yan pairs,
              times data over DYJetsToLL.root at 89-93 GeV in the same cells and variant.  The two cross sections are
              the ones of the open-data H -> tau tau tutorial AS I RECALL THEM (not fetched; the two event counts are
              the files' own and agree with the same recollection).  No trigger requirement on the simulation.
  data        the surplus of pairs with missing transverse momentum above 60 GeV over what the peak's fraction
              predicts (background subtracted with the variant's k; the peak's fraction carried to other masses with
              the Drell-Yan simulation's ratio).  Its ratio to the simulation's prediction of the same quantity in
              101-120 GeV fixes the scale kappa of the top-like template; 97-101 is then a test.
  refit       variant P with kappa x (simulated top pairs) subtracted from both signs: "P - top".

Also: the same fits on TauPlusX (single-muon and muon + tau triggers; it has the muon identification flags), with
"T" = both muons pass the tight identification; what the pairs without two global tracks are (which muon, and in the
simulation how well such muons are measured).

Known answers (gates)
  KE1  opposite-sign pairs: 5,840,185, and per cell and bin equal to the layer's cache (os_Z) within 2 pairs.
  KE2  same-sign pairs, all: per cell and bin equal to the layer's cache (ss_Z) within 2 pairs.
  KE3  variant A gives the excess of zw_global.json (cells 4 + 9, 97-101): ratio equal to 1e-6.
Predictions, written before the first run (2026-12-09; probabilities mine).  Seen before writing them: zw_global's
numbers (all -> two global tracks with the UNrestricted template: 2,057 -> 1,208 pairs; the shares of pairs without
two global tracks per region in data and simulation) and the extraction's totals (top simulation: 42,499 opposite
and 23,270 same sign between 60 and 120 GeV, all cells).
  PR1 (0.6)   variant G, cells 4 + 9, 97-101: the excess is between 900 and 1,500 pairs.
  PR2 (0.6)   variant P differs from G by less than 150 pairs there.
  PR3 (0.55)  the top simulation gives between 200 and 500 opposite-sign pairs there (variant P) and less than a
              quarter as many same-sign pairs.
  PR4 (0.5)   the data's surplus of pairs with MET > 60 GeV there is between 1.0 and 1.8 times the top simulation's.
  PR5 (0.3)   "P - top": the excess there is below 2.5 of its errors.
  PR6 (0.6)   TauPlusX, both muons tight: data over model minus 1 at 97-101 in cells 4 + 9 is within 0.010 of the
              DoubleMuParked variant P's.
usage: python -B zw_refit.py -> zw_refit.json, zw_refit.npz
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zw_global as G  # noqa: E402

CACHE = "D:/otus_program_data/probe_cache/z_wing_2026-12-09"
XS_TT, N_TT, XS_DY, N_DY = 225.2, 6423106, 3503.7, 30458871          # pb and generated events; see the docstring
MET_CUT, MET_VETO, ISO_CUT, DXY_CUT = 60.0, 40.0, 0.25, 0.05
REG = ["%d-%d" % r for r in G.REGIONS]
FAR = ("101-106", "106-120")


def load(names):
    acc = {}
    for nm in names:
        with np.load(os.path.join(CACHE, "pairs_%s.npz" % nm)) as z:
            for k in z.files:
                acc.setdefault(k, []).append(z[k])
    d = {k: np.concatenate(v) for k, v in acc.items()}
    d["cell"] = G.cell_of(d["pt1"].astype(np.float64), d["eta1"].astype(np.float64), d["pt2"].astype(np.float64), d["eta2"].astype(np.float64))
    g1, g2 = d["dxy1"] > -900, d["dxy2"] > -900
    d["g1"], d["g2"] = g1, g2
    d["A"] = np.ones(d["m"].size, bool)
    d["G"] = g1 & g2
    d["P"] = d["G"] & (np.abs(d["dxy1"]) < DXY_CUT) & (np.abs(d["dxy2"]) < DXY_CUT)
    d["PI"] = d["P"] & (d["iso1"] < ISO_CUT) & (d["iso2"] < ISO_CUT) & (d["iso1"] > -900) & (d["iso2"] > -900)
    d["PM"] = d["P"] & (d["met"] < MET_VETO)
    if "tight1" in d:
        d["T"] = (d["tight1"] == 1) & (d["tight2"] == 1)
    return d


def hists(d, v, extra=None):
    k = d[v] if extra is None else (d[v] & extra)
    return G.sums(d["m"], d["cell"], k & d["os"]), G.sums(d["m"], d["cell"], k & ~d["os"])


def region_sum(h, cells, lo, hi):
    """Sum of the count histogram h (ncell, 3, NB) over the given cells and the bins inside [lo, hi)."""
    kk = (G.CEN > lo) & (G.CEN < hi)
    return float(sum(h[G.CELLS.index(c), 0][kk].sum() for c in cells))


def k_of(rec, c):
    return rec[str(c)]["k0"] + rec[str(c)]["k1"] * G.XN


def sub_sum(os_h, ss_h, rec, cells, lo, hi):
    """Opposite sign minus k x same sign over the cells and the region; returns the value and its variance."""
    kk = (G.CEN > lo) & (G.CEN < hi)
    val = var = 0.0
    for c in cells:
        i, k = G.CELLS.index(c), k_of(rec, c)
        val += float((os_h[i, 0] - k * ss_h[i, 0])[kk].sum())
        var += float((os_h[i, 0] + k * k * ss_h[i, 0])[kk].sum())
    return val, var


def show(name, grp, rec, g="4+9"):
    r = grp[g]
    print("%-8s %s | 81-85 %.4f  85-89 %.4f  89-93 %.4f  93-97 %.4f  97-101 %.4f +- %.4f (%+6.0f +- %.0f)  101-106 %.4f (%+5.0f +- %.0f) | chi2 c4 %.1f c9 %.1f | k0 %.2f %.2f" % (
        name, g, r["81-85"]["ratio"], r["85-89"]["ratio"], r["89-93"]["ratio"], r["93-97"]["ratio"], r["97-101"]["ratio"], r["97-101"]["ratio_err"],
        r["97-101"]["excess_pairs"], r["97-101"]["excess_err"], r["101-106"]["ratio"], r["101-106"]["excess_pairs"], r["101-106"]["excess_err"],
        rec["4"]["chi2"], rec["9"]["chi2"], rec["4"]["k0"], rec["9"]["k0"]), flush=True)


def main():
    t0 = time.time()
    out = {"label": "probe; the Z's excess at 97-101 GeV taken apart", "known_answers": {}, "predictions": {}, "variants": {}, "top": {}, "tau": {}}
    zs = np.load(os.path.join(G.RN, "rn_z_shape.npz"))
    hist = zs["hist_zh"]
    cache = np.load(os.path.join(G.TP, "layer_all_cs0", "cache.npz"))
    prev = json.load(open(os.path.join(HERE, "zw_global.json"), encoding="utf-8"))
    d = load(["dmB", "dmC"])
    nc = len(G.CELLS)

    # ---- known answers
    osA, ssA = hists(d, "A")
    n_os = int(d["os"].sum())
    d_os = float(np.abs(osA[:, 0] - cache["os_Z"][:nc, 0]).max())
    d_ss = float(np.abs(ssA[:, 0] - cache["ss_Z"][:nc, 0]).max())
    ke1, ke2 = bool(n_os == 5840185 and d_os <= 2.0), bool(d_ss <= 2.0)
    out["known_answers"]["KE1"] = {"opposite_sign_pairs": n_os, "largest_count_difference_in_a_bin": d_os, "pass": ke1}
    out["known_answers"]["KE2"] = {"same_sign_pairs_in_the_six_cells": float(ssA[:, 0].sum()), "cache": float(cache["ss_Z"][:nc, 0].sum()),
                                   "largest_count_difference_in_a_bin": d_ss, "pass": ke2}
    recA, grpA = G.analyse(osA, ssA, hist)
    a, b = grpA["4+9"]["97-101"], prev["fit_all_pairs"]["groups"]["4+9"]["97-101"]
    ke3 = bool(abs(a["ratio"] / b["ratio"] - 1.0) < 1e-6)
    out["known_answers"]["KE3"] = {"ratio_here": a["ratio"], "ratio_zw_global": b["ratio"], "excess_here": a["excess_pairs"], "pass": ke3}
    print("KE1 %s (pairs %d, bin diff %.1f)  KE2 %s (bin diff %.1f)  KE3 %s (%.6f vs %.6f)" % ("pass" if ke1 else "FAIL", n_os, d_os, "pass" if ke2 else "FAIL", d_ss,
          "pass" if ke3 else "FAIL", a["ratio"], b["ratio"]), flush=True)
    if not (ke1 and ke2 and ke3):
        out["stopped"] = "a known answer failed; nothing below was run"
        json.dump(out, open(os.path.join(HERE, "zw_refit.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")

    # ---- the variants on DoubleMuParked
    keep = {}
    for v in ("A", "G", "P", "PI", "PM"):
        o, s = hists(d, v)
        rec, grp = G.analyse(o, s, hist)
        keep[v] = (o, s, rec, grp)
        out["variants"][v] = {"cells": rec, "groups": grp, "opposite_sign_pairs": float(o[:, 0].sum()), "same_sign_pairs": float(s[:, 0].sum()),
                              "same_sign_cells_4_9": float(s[G.CELLS.index(4), 0].sum() + s[G.CELLS.index(9), 0].sum()),
                              "opposite_sign_cells_4_9": float(o[G.CELLS.index(4), 0].sum() + o[G.CELLS.index(9), 0].sum())}
        show(v, grp, rec)
    eG, eP = keep["G"][3]["4+9"]["97-101"], keep["P"][3]["4+9"]["97-101"]
    out["predictions"]["PR1"] = {"excess_G": eG["excess_pairs"], "err": eG["excess_err"], "hit": bool(900.0 < eG["excess_pairs"] < 1500.0)}
    out["predictions"]["PR2"] = {"excess_P": eP["excess_pairs"], "excess_G": eG["excess_pairs"], "hit": bool(abs(eP["excess_pairs"] - eG["excess_pairs"]) < 150.0)}

    # ---- top-like pairs: simulation normalised through the Drell-Yan peak
    tt, dy = load(["tt"]), load(["dy"])
    per_tt = (XS_TT / N_TT) / (XS_DY / N_DY)
    top = {"per_simulated_top_pair_in_simulated_DY_pairs": per_tt, "cross_sections_pb_recalled_not_fetched": {"ttbar": XS_TT, "DY": XS_DY},
           "generated_events_from_the_files": {"ttbar": N_TT, "DY": N_DY}}
    scale = {}
    for v in ("A", "G", "P"):
        o, s, rec, grp = keep[v]
        to, ts = hists(tt, v)
        do, ds = hists(dy, v)
        row = {}
        for g, cs in (("4+9", (4, 9)), ("8+13", (8, 13)), ("14", (14,))):
            sc = per_tt * region_sum(o, cs, 89, 93) / region_sum(do, cs, 89, 93)
            scale[(v, g)] = sc
            row[g] = {"scale_per_simulated_top_pair": sc, "data_over_DY_simulation_at_the_peak": region_sum(o, cs, 89, 93) / region_sum(do, cs, 89, 93),
                      "expected_opposite_sign": {r: sc * region_sum(to, cs, lo, hi) for r, (lo, hi) in zip(REG, G.REGIONS)},
                      "expected_same_sign": {r: sc * region_sum(ts, cs, lo, hi) for r, (lo, hi) in zip(REG, G.REGIONS)},
                      "simulated_pairs_opposite_sign_97_101": region_sum(to, cs, 97, 101)}
        top[v] = row
    eo, es = top["P"]["4+9"]["expected_opposite_sign"]["97-101"], top["P"]["4+9"]["expected_same_sign"]["97-101"]
    out["predictions"]["PR3"] = {"expected_opposite_sign": eo, "expected_same_sign": es, "hit": bool(200.0 < eo < 500.0 and es < 0.25 * eo)}
    print("top simulation, variant P, cells 4+9: opposite sign per region", {r: round(x) for r, x in top["P"]["4+9"]["expected_opposite_sign"].items()}, flush=True)
    print("                                      same sign per region    ", {r: round(x) for r, x in top["P"]["4+9"]["expected_same_sign"].items()}, flush=True)

    # ---- top-like pairs: the data's surplus at high missing transverse momentum (variant P, cells 4 + 9)
    cs = (4, 9)
    o, s, rec, grp = keep["P"]
    oh, sh = hists(d, "P", d["met"] > MET_CUT)
    to, ts = hists(tt, "P")
    toh, tsh = hists(tt, "P", tt["met"] > MET_CUT)
    do, _ = hists(dy, "P")
    doh, _ = hists(dy, "P", dy["met"] > MET_CUT)
    hi_p, vhi_p = sub_sum(oh, sh, rec, cs, 89, 93)
    tot_p, vtot_p = sub_sum(o, s, rec, cs, 89, 93)
    f_peak, ef_peak = hi_p / tot_p, np.sqrt(vhi_p) / tot_p
    fd_peak = region_sum(doh, cs, 89, 93) / region_sum(do, cs, 89, 93)
    sc = scale[("P", "4+9")]
    met = {"threshold_GeV": MET_CUT, "fraction_above_at_the_peak_data": f_peak, "its_error": ef_peak, "fraction_above_at_the_peak_DY_simulation": fd_peak,
           "top_simulation_fraction_above_60_120": region_sum(toh, cs, 60, 120) / region_sum(to, cs, 60, 120), "regions": {}}
    for r, (lo, hi) in zip(REG, G.REGIONS):
        nd, nh = region_sum(do, cs, lo, hi), region_sum(doh, cs, lo, hi)
        rho, erho = (nh / nd) / fd_peak, np.sqrt(max(nh, 1.0)) / nd / fd_peak
        hi_r, vhi = sub_sum(oh, sh, rec, cs, lo, hi)
        tot_r, _ = sub_sum(o, s, rec, cs, lo, hi)
        surplus = hi_r - f_peak * rho * tot_r
        err = np.sqrt(vhi + (tot_r * rho * ef_peak) ** 2 + (f_peak * tot_r * erho) ** 2)
        t_hi, _ = sub_sum(toh, tsh, rec, cs, lo, hi)
        t_tot, _ = sub_sum(to, ts, rec, cs, lo, hi)
        pred = sc * (t_hi - f_peak * rho * t_tot)
        met["regions"][r] = {"DY_simulation_fraction_over_the_peaks": rho, "data_pairs_above": region_sum(oh, cs, lo, hi), "data_same_sign_above": region_sum(sh, cs, lo, hi),
                             "surplus": surplus, "surplus_err": float(err), "top_simulation_prediction": pred,
                             "top_simulation_all_MET_minus_k_same_sign": sc * t_tot}
    far_s = sum(met["regions"][r]["surplus"] for r in FAR)
    far_e = np.sqrt(sum(met["regions"][r]["surplus_err"] ** 2 for r in FAR))
    far_p = sum(met["regions"][r]["top_simulation_prediction"] for r in FAR)
    kappa, ekappa = far_s / far_p, far_e / far_p
    w = met["regions"]["97-101"]
    met["kappa_from_101_120"] = {"value": kappa, "err": float(ekappa)}
    met["test_97_101"] = {"surplus": w["surplus"], "err": w["surplus_err"], "prediction_times_kappa": kappa * w["top_simulation_prediction"],
                          "surplus_over_simulation": w["surplus"] / w["top_simulation_prediction"], "its_error": w["surplus_err"] / w["top_simulation_prediction"]}
    top["missing_transverse_momentum"] = met
    out["predictions"]["PR4"] = {"surplus_over_simulation": met["test_97_101"]["surplus_over_simulation"], "err": met["test_97_101"]["its_error"],
                                 "hit": bool(1.0 < met["test_97_101"]["surplus_over_simulation"] < 1.8)}
    print("MET > %.0f GeV, variant P, cells 4+9: fraction at the peak data %.5f +- %.5f, DY simulation %.5f; top simulation %.3f" % (
        MET_CUT, f_peak, ef_peak, fd_peak, met["top_simulation_fraction_above_60_120"]))
    for r in REG:
        q = met["regions"][r]
        print("   %-8s surplus %+7.0f +- %4.0f   top simulation %+7.0f   (rho %.3f; pairs above %d, same sign above %d)" % (
            r, q["surplus"], q["surplus_err"], q["top_simulation_prediction"], q["DY_simulation_fraction_over_the_peaks"], q["data_pairs_above"], q["data_same_sign_above"]))
    print("   kappa from 101-120: %.2f +- %.2f ; at 97-101 surplus / simulation = %.2f +- %.2f" % (kappa, ekappa, met["test_97_101"]["surplus_over_simulation"], met["test_97_101"]["its_error"]), flush=True)

    # ---- refit with the top-like template subtracted (variant P), for kappa and for the simulation's own normalisation
    for tag, kap in (("P-top", kappa), ("P-top_sim", 1.0)):
        o2 = o.copy()
        s2 = s.copy()
        for i, c in enumerate(G.CELLS):
            g = "4+9" if c in (4, 9) else ("8+13" if c in (8, 13) else "14")
            scc = kap * scale[("P", g)] if c != 19 else 0.0
            o2[i] = o[i] - scc * to[i]
            s2[i] = np.where(s[i, 0] - scc * ts[i, 0] >= 0, s[i] - scc * ts[i], s[i])
        rec2, grp2 = G.analyse(o2, s2, hist)
        # the variance of a bin is the data's, not the subtracted count's: put the excess error back from variant P
        for g in grp2:
            for r in grp2[g]:
                grp2[g][r]["excess_err"] = grp[g][r]["excess_err"]
                grp2[g][r]["ratio_err"] = grp[g][r]["ratio_err"]
        keep[tag] = (o2, s2, rec2, grp2)
        out["variants"][tag] = {"cells": rec2, "groups": grp2, "kappa": kap}
        show(tag, grp2, rec2)
    eT = keep["P-top"][3]["4+9"]["97-101"]
    out["predictions"]["PR5"] = {"excess": eT["excess_pairs"], "err": eT["excess_err"], "in_errors": eT["excess_pairs"] / eT["excess_err"],
                                 "hit": bool(abs(eT["excess_pairs"]) < 2.5 * eT["excess_err"])}
    out["top"] = top

    # ---- TauPlusX
    tau = load(["tauB", "tauC"])
    for v in ("A", "G", "P", "T"):
        o_, s_ = hists(tau, v)
        rec_, grp_ = G.analyse(o_, s_, hist)
        out["tau"][v] = {"cells": rec_, "groups": grp_, "opposite_sign_pairs": float(o_[:, 0].sum()), "same_sign_pairs": float(s_[:, 0].sum())}
        keep["tau" + v] = (o_, s_, rec_, grp_)
        show("tau " + v, grp_, rec_)
    rT, rP = out["tau"]["T"]["groups"]["4+9"]["97-101"]["ratio"], eP["ratio"]
    out["predictions"]["PR6"] = {"tau_T_ratio_minus_1": rT - 1.0, "DoubleMuParked_P_ratio_minus_1": rP - 1.0, "hit": bool(abs(rT - rP) < 0.010)}

    # ---- what the pairs without two global tracks are
    zwin = d["os"] & (d["m"] >= 81) & (d["m"] < 101)
    comp = {"window_81_101_opposite_sign": int(zwin.sum()), "first_muon_only_lacks_it": int((zwin & ~d["g1"] & d["g2"]).sum()),
            "second_muon_only_lacks_it": int((zwin & d["g1"] & ~d["g2"]).sum()), "both_lack_it": int((zwin & ~d["g1"] & ~d["g2"]).sum()),
            "global_but_dxy_above_cut": int((zwin & d["G"] & ~d["P"]).sum())}
    t_ok = tau["os"] & (tau["m"] >= 81) & (tau["m"] < 101)
    for i in ("1", "2"):
        ng = t_ok & ~tau["g" + i]
        comp["TauPlusX_muon%s_without_global_track" % i] = int(ng.sum())
        comp["TauPlusX_muon%s_without_global_track_share_with_soft_identification" % i] = float((tau["soft" + i][ng] == 1).mean()) if ng.any() else None
    # simulation: how well are matched muons without a global track measured?
    acc = {k: [] for k in ("gen_pt", "reco_pt", "dxy", "dR", "reco_eta")}
    for p in sorted(glob.glob(os.path.join(G.SIM, "part-*.npz"))):
        with np.load(p) as z:
            gsel = (z["reco_pt"] > 20.0) & (np.abs(z["reco_eta"]) < 2.4) & (z["reco_charge"] != 0)
            for k in acc:
                acc[k].append(z[k][gsel])
    sm = {k: np.concatenate(v).astype(np.float64) for k, v in acc.items()}
    r = sm["reco_pt"] / sm["gen_pt"] - 1.0
    for name, mk in (("with_a_global_track", sm["dxy"] > -900), ("without", sm["dxy"] <= -900)):
        q = np.quantile(r[mk], [0.1587, 0.5, 0.8413])
        comp["simulation_muons_pt_above_20_%s" % name] = {"muons": int(mk.sum()), "half_width_68_of_reco_over_gen_pt": float(0.5 * (q[2] - q[0])), "median": float(q[1]),
                                                           "share_beyond_5_percent": float(np.mean(np.abs(r[mk]) > 0.05)), "share_beyond_20_percent": float(np.mean(np.abs(r[mk]) > 0.20)),
                                                           "share_with_DeltaR_below_0p01": float(np.mean(sm["dR"][mk] < 0.01))}
    out["pairs_without_two_global_tracks"] = comp
    print(json.dumps(comp)[:1400])

    # ---- surplus of pairs without two global tracks at 97-101, cells 4 + 9: data, and what the simulation's class would give
    pd_, ps_ = prev["shares_data"]["cells_4_9"], prev["shares_fullsim"]["cells_4_9"]
    rr = lambda t, k: t[k]["not_both"] / t[k]["both"]
    out["wing_surplus_of_the_class"] = {"data_pairs": pd_["97-101"]["not_both"] - pd_["97-101"]["both"] * rr(pd_, "89-93"),
                                        "if_data_had_the_simulations_class": pd_["97-101"]["both"] * (rr(ps_, "97-101") - rr(ps_, "89-93"))}
    print("surplus of the class at 97-101 (cells 4+9): data %.0f pairs; with the simulation's class %.0f" % (
        out["wing_surplus_of_the_class"]["data_pairs"], out["wing_surplus_of_the_class"]["if_data_had_the_simulations_class"]))
    for k, v in out["predictions"].items():
        print(k, "hit" if v["hit"] else "MISS", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != "hit"})
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "zw_refit.json"), "w", encoding="utf-8"), indent=1)
    save = {"centres": G.CEN, "cells": np.array(G.CELLS), "hist_zh": hist}
    for v, (o_, s_, _, _) in keep.items():
        save["os_" + v.replace("-", "_").replace(" ", "_")] = o_
        save["ss_" + v.replace("-", "_").replace(" ", "_")] = s_
    np.savez_compressed(os.path.join(HERE, "zw_refit.npz"), **save)
    print("wall %.0f s" % out["wall_s"])


if __name__ == "__main__":
    main()

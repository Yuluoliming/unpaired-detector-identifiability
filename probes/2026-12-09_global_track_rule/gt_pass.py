# -*- coding: utf-8 -*-
"""The probability that a muon has a global track: a table from the full simulation, tested on data (probe; CPU).

Label: probe; my check (Fable), no second implementation.  Numbers not to be quoted.

Why.  Ziqing 2026-12-09: the Z and Upsilon data keep only pairs in which both muons have a global track, and the model
is multiplied by the pass probability.  The model's pairs are truth-level pairs, so the probability has to be a function
of truth kinematics (2026-12-04: a weight that contains the measured pT can only be evaluated on the mass shell).
The full simulation (open-data record 12353, DYJetsToLL) holds, for every reconstructed muon matched to a generated
one, the generated pT, eta, charge and the stored impact parameter (-999 without a global track).

The table.  Events with exactly two reconstructed muons, both in the file, both reco pT > 3.5 GeV and |eta| < 2.4,
opposite reconstructed charge, generated mass in [60, 120) GeV: the selection of the data's pair files.  Per muon:
p(charge, generated eta, generated pT) = muons with a stored impact parameter / all muons, in the bins of gt_common.
    sparse bins   a bin with fewer than 400 muons takes the value of its (eta, pT) bin with the charges together; if
                  that has fewer than 400, the value of its eta bin (all pT, both charges).  400: the binomial error of
                  a probability of 0.97 is then 0.9%, below the differences between neighbouring eta bins (measured
                  here, printed as "spread across eta").
    why eta, pT, charge and not phi   the rows of the field solve are bins of the stored direction; a dependence on phi
                  does not change the mass composition inside a row.  Not measured.
The pair's probability is the product for the two muons.  That is an assumption; it is tested below.

Tests (data are counted, nothing is fitted here):
  simulation   observed share of kept pairs against the mean of the product, by cell, by the sign of
               D = phi(mu-) - phi(mu+), by |D| tercile and by reconstructed-mass region.
  Z data       share of kept pairs per cell from the fitted signal yields of zw_refit.json (variants G and A), against
               the simulation's share in the same cell and against the table applied to the kept data pairs of the
               core 89-93 GeV (estimate of all pairs: sum over kept pairs of 1 / (p+ p-), reconstructed kinematics).
  Upsilon(1S), J/psi   per cell and sign of D: (kept core - kept background) / (all core - all background), against
               the same estimate from the table.  Background: J/psi, the two side bands 0.17 to 0.23 GeV from the pole
               (ds_pass.py); Upsilon(1S), a straight line in counts per GeV through [8.6, 9.1) and [10.6, 11.4) GeV,
               evaluated over the core |m - 9.4603| < 0.18 GeV.  Above the trigger steps (softer muon >= 8, harder >= 13).

Known answers (written before the run, 2026-12-09):
  KP1  Z data, all cells, mass in [60, 120): opposite-sign pairs 5,840,185 exactly (the count of 2026-12-08 and of
       zw_extract.py).
  KP2  simulation: the share of pairs with both muons kept equals 0.9707 within 0.002 (pairs of 60-120 GeV; 2026-12-09
       zw_refit.py counted it on DYJetsToLL.root, an independent reading of the same simulation).
Predictions (2026-12-09, before the run; probability):
  PP1 (0.7) simulation, muons of generated pT >= 20 GeV: 1.5% to 2.5% have no global track; at least one eta bin of
            width 0.1 exceeds 4%.
  PP2 (0.6) simulation: observed and predicted kept shares agree within 0.003 in all six cells and both signs of D.
  PP3 (0.6) Z data: the kept share per cell from the fitted yields is within 0.005 of the simulation's, five cells.
  PP4 (0.4) Upsilon(1S): observed kept share within 0.02 of the table's estimate in at least 12 of the 16 classes
            (8 cells x sign of D).  If it holds, the table serves the Upsilon as well.
  PP5 (0.9) J/psi: for D < 0 (bending towards each other) the table overestimates the kept share by more than 0.10 in
            every |eta| row (the known loss of 2026-12-03; this shows the test can fail).
usage: python -B gt_pass.py  ->  gt_pass_map.npz, gt_pass.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import gt_common as G  # noqa: E402

SIM = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1"
ZW = "D:/otus_program_data/probe_cache/z_wing_2026-12-09"
DXY = "D:/otus_program_data/dimuon_dxy_v1"
ZREF = os.path.join(PROBES, "2026-12-09_z_wing_global_tracks", "zw_refit.json")
REGIONS = ((60, 76), (76, 81), (81, 85), (85, 89), (89, 93), (93, 97), (97, 101), (101, 106), (106, 120))


def sim_pairs():
    cols = ("event_index", "muon_index", "nMuon", "gen_pt", "gen_eta", "gen_phi", "gen_charge", "reco_pt", "reco_eta", "reco_phi", "reco_charge", "dxy", "dxyErr")
    acc = {k: [] for k in cols}
    for i, p in enumerate(sorted(glob.glob(os.path.join(SIM, "part-*.npz")))):
        with np.load(p) as z:
            ok = (z["nMuon"] == 2) & (z["reco_pt"] > 3.5) & (np.abs(z["reco_eta"]) < 2.4) & (z["reco_charge"] != 0)
            for k in cols:
                a = z[k][ok]
                acc[k].append(a.astype(np.int64) + (i << 40) if k == "event_index" else a)
    r = {k: np.concatenate(v) for k, v in acc.items()}
    order = np.lexsort((r["muon_index"], r["event_index"]))
    ev = r["event_index"][order]
    first = np.flatnonzero(np.r_[True, ev[1:] != ev[:-1]])
    count = np.diff(np.r_[first, ev.size])
    a, b = order[first[count == 2]], order[first[count == 2] + 1]
    opp = r["reco_charge"][a].astype(np.int64) * r["reco_charge"][b].astype(np.int64) < 0
    a, b = a[opp], b[opp]
    pos_a = r["reco_charge"][a] > 0
    ip, im = np.where(pos_a, a, b), np.where(pos_a, b, a)                      # index of the positive and of the negative muon
    g = lambda k, i: r[k][i].astype(np.float64)
    d = {"gpt_p": g("gen_pt", ip), "geta_p": g("gen_eta", ip), "gphi_p": g("gen_phi", ip), "gpt_n": g("gen_pt", im), "geta_n": g("gen_eta", im), "gphi_n": g("gen_phi", im),
         "pt_p": g("reco_pt", ip), "eta_p": g("reco_eta", ip), "phi_p": g("reco_phi", ip), "pt_n": g("reco_pt", im), "eta_n": g("reco_eta", im), "phi_n": g("reco_phi", im),
         "ok_p": G.muon_has_ip(r["dxy"][ip], r["dxyErr"][ip]), "ok_n": G.muon_has_ip(r["dxy"][im], r["dxyErr"][im]),
         "gq_p": r["gen_charge"][ip].astype(np.int64), "gq_n": r["gen_charge"][im].astype(np.int64)}
    d["m_gen"] = G.mass(d["gpt_p"], d["geta_p"], d["gphi_p"], d["gpt_n"], d["geta_n"], d["gphi_n"])
    d["m"] = G.mass(d["pt_p"], d["eta_p"], d["phi_p"], d["pt_n"], d["eta_n"], d["phi_n"])
    keep = (d["m_gen"] >= 60.0) & (d["m_gen"] < 120.0) & (d["gq_p"] > 0) & (d["gq_n"] < 0)
    return {k: v[keep] for k, v in d.items()}, int(a.size), int(keep.sum())


def build_map(s):
    """p[charge, eta, pT] with the sparse-bin rule; also the counts and the level each bin took."""
    n_all, n_ok = np.zeros((2, G.NETA, G.NPT)), np.zeros((2, G.NETA, G.NPT))
    for c, tag in ((1, "p"), (0, "n")):
        ie, ip = G.map_index(s["gpt_" + tag], s["geta_" + tag])
        idx = ie * G.NPT + ip
        n_all[c] = np.bincount(idx, minlength=G.NETA * G.NPT).reshape(G.NETA, G.NPT)
        n_ok[c] = np.bincount(idx, weights=s["ok_" + tag].astype(np.float64), minlength=G.NETA * G.NPT).reshape(G.NETA, G.NPT)
    both_all, both_ok = n_all.sum(axis=0), n_ok.sum(axis=0)
    row_all, row_ok = both_all.sum(axis=1), both_ok.sum(axis=1)
    p = np.empty_like(n_all)
    level = np.zeros(n_all.shape, dtype=np.int64)
    for c in range(2):
        own = n_all[c] >= G.NMIN
        mid = (~own) & (both_all >= G.NMIN)
        low = ~(own | mid)
        p[c] = np.where(own, n_ok[c] / np.maximum(n_all[c], 1.0), np.where(mid, both_ok / np.maximum(both_all, 1.0), (row_ok / np.maximum(row_all, 1.0))[:, None]))
        level[c] = np.where(own, 0, np.where(mid, 1, 2))
    return p, n_all, n_ok, level


def share_test(ok, pred, classes, names):
    out = {}
    for c, name in zip(classes, names):
        n = int(c.sum())
        if n == 0:
            continue
        obs, pr = float(ok[c].mean()), float(pred[c].mean())
        out[name] = {"pairs": n, "observed": obs, "predicted": pr, "difference": obs - pr, "difference_in_binomial_errors": (obs - pr) / np.sqrt(max(pr * (1.0 - pr), 1e-12) / n)}
    return out


def read_pairs(paths, lo, hi, opposite=True):
    acc = {}
    for p in paths:
        with np.load(p) as z:
            m = np.asarray(z["m"], dtype=np.float64)
            keep = (m >= lo) & (m < hi)
            if "os" in z.files:
                keep &= (z["os"] == opposite)
            for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "dxy1", "dxy2", "dxyErr1", "dxyErr2"):
                acc.setdefault(k, []).append(np.asarray(z[k])[keep].astype(np.float64))
            acc.setdefault("m", []).append(m[keep])
    d = {k: np.concatenate(v) for k, v in acc.items()}
    pos1 = d["q1"] > 0
    pick = lambda a, b: (np.where(pos1, d[a], d[b]), np.where(pos1, d[b], d[a]))
    (d["pt_p"], d["pt_n"]), (d["eta_p"], d["eta_n"]), (d["phi_p"], d["phi_n"]) = pick("pt1", "pt2"), pick("eta1", "eta2"), pick("phi1", "phi2")
    d["ok"] = G.has_ip(d["dxy1"], d["dxy2"], d["dxyErr1"], d["dxyErr2"])
    d["D"] = G.wrap(d["phi_n"] - d["phi_p"])
    d["cell"] = G.cell_of(d["pt1"], d["eta1"], d["pt2"], d["eta2"])
    d["steps"] = (np.minimum(d["pt1"], d["pt2"]) >= 8.0) & (np.maximum(d["pt1"], d["pt2"]) >= 13.0)
    return d


def onium_test(d, p, core, bkg, label):
    """Per cell and sign of D: the signal's kept share (background removed) against the table's estimate from the kept core pairs."""
    w = 1.0 / G.pair_pass(p, d["pt_p"], d["eta_p"], d["pt_n"], d["eta_n"])
    out = {}
    for c in G.ONIA_CELLS:
        for sgn, sname in ((1, "D>0"), (-1, "D<0")):
            sel = d["steps"] & (d["cell"] == c) & (np.sign(d["D"]) == sgn)
            in_core = sel & core(d["m"])
            n_all, n_kept = float(in_core.sum()), float((in_core & d["ok"]).sum())
            b_all, b_kept = bkg(d["m"][sel]), bkg(d["m"][sel & d["ok"]])
            s_all, s_kept = n_all - b_all, n_kept - b_kept
            if s_all <= 0:
                continue
            obs = s_kept / s_all
            err = np.sqrt(max(obs * (1.0 - obs), 1e-9) / s_all + (b_all + b_kept) / s_all ** 2 * 0.25)      # binomial plus a quarter of the subtraction's own counting error
            est_all = float(w[in_core & d["ok"]].sum()) - b_kept * float(np.mean(w[in_core & d["ok"]])) if n_kept > 0 else np.nan
            pred = s_kept / est_all if est_all and est_all > 0 else np.nan
            out["%s cell %d %s" % (label, c, sname)] = {"signal_all": s_all, "signal_kept": s_kept, "background_all": b_all, "background_kept": b_kept,
                                                       "observed": obs, "error": float(err), "table": float(pred), "observed_minus_table": float(obs - pred)}
    return out


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; pass probability of the rule 'both muons have a global track'; not results"}
    s, n_pairs, n_kept_sel = sim_pairs()
    log("simulation: opposite-charge pairs of two-muon events %d, generated mass in 60-120 and charges matched %d   (%.0f s)" % (n_pairs, n_kept_sel, time.time() - t0))
    p, n_all, n_ok, level = build_map(s)
    np.savez_compressed(os.path.join(HERE, "gt_pass_map.npz"), p=p, n_all=n_all, n_ok=n_ok, level=level, eta_edges=G.ETA_EDGES, pt_edges=G.PT_EDGES)
    hi = np.r_[s["gpt_p"], s["gpt_n"]] >= 20.0
    okm = np.r_[s["ok_p"], s["ok_n"]]
    etam = np.r_[s["geta_p"], s["geta_n"]]
    fail20 = 1.0 - float(okm[hi].mean())
    ie = np.clip(np.searchsorted(G.ETA_EDGES, etam[hi], side="right") - 1, 0, G.NETA - 1)
    fail_eta = 1.0 - np.bincount(ie, weights=okm[hi].astype(np.float64), minlength=G.NETA) / np.maximum(np.bincount(ie, minlength=G.NETA), 1)
    pt_all, pt_ok = n_all.sum(axis=(0, 1)), n_ok.sum(axis=(0, 1))
    out["simulation"] = {"pairs": int(s["m"].size), "muons_without_global_track_pt_ge_20": fail20, "by_eta_bin_pt_ge_20": [float(v) for v in fail_eta],
                         "largest_eta_bin": float(fail_eta.max()), "spread_across_eta": float(np.std(fail_eta)),
                         "by_pt_bin": {"edges": [float(v) for v in G.PT_EDGES], "muons": [float(v) for v in pt_all], "without_global_track": [float(1.0 - a / max(b, 1.0)) for a, b in zip(pt_ok, pt_all)]},
                         "bins_by_level": {"own": int((level == 0).sum()), "charges_together": int((level == 1).sum()), "eta_row": int((level == 2).sum())}}
    log("PP1: muons of pT >= 20 without a global track %.4f ; largest eta bin %.4f ; spread across eta bins %.4f ; bins by level %s" % (fail20, fail_eta.max(), np.std(fail_eta), out["simulation"]["bins_by_level"]))
    log("     by pT bin (edges %s): %s" % (" ".join("%g" % v for v in G.PT_EDGES[:-1]), " ".join("%.3f" % v for v in out["simulation"]["by_pt_bin"]["without_global_track"])))
    ok2 = s["ok_p"] & s["ok_n"]
    pred = G.pair_pass(p, s["gpt_p"], s["geta_p"], s["gpt_n"], s["geta_n"])
    cell = G.cell_of(s["pt_p"], s["eta_p"], s["pt_n"], s["eta_n"])
    D = G.wrap(s["phi_n"] - s["phi_p"])
    aD = np.abs(D)
    t1, t2 = np.quantile(aD, [1 / 3, 2 / 3])
    in_range = (s["m"] >= 60.0) & (s["m"] < 120.0)
    kp2 = float(ok2[in_range].mean())
    T = out["simulation"]["factorisation"] = {
        "by_cell": share_test(ok2, pred, [cell == c for c in G.Z_CELLS], ["cell %d" % c for c in G.Z_CELLS]),
        "by_sign_of_D": share_test(ok2, pred, [D > 0, D < 0], ["D>0", "D<0"]),
        "by_cell_and_sign": share_test(ok2, pred, [(cell == c) & (np.sign(D) == sg) for c in G.Z_CELLS for sg in (1, -1)], ["cell %d %s" % (c, n) for c in G.Z_CELLS for n in ("D>0", "D<0")]),
        "by_abs_D_tercile": share_test(ok2, pred, [aD < t1, (aD >= t1) & (aD < t2), aD >= t2], ["low", "mid", "high"]),
        "by_reconstructed_mass": share_test(ok2, pred, [(s["m"] >= a) & (s["m"] < b) for a, b in REGIONS], ["%d-%d" % r for r in REGIONS])}
    worst = max(abs(v["difference"]) for v in T["by_cell_and_sign"].values())
    out["KP2"] = {"share_of_pairs_kept_60_120": kp2, "pass": bool(abs(kp2 - 0.9707) < 0.002)}
    out["PP1"] = {"hit": bool(0.015 <= fail20 <= 0.025 and fail_eta.max() > 0.04)}
    out["PP2"] = {"largest_difference_cells_x_sign": worst, "hit": bool(worst < 0.003)}
    log("KP2: simulation, share of pairs kept (reconstructed mass 60-120) %.4f -> %s" % (kp2, out["KP2"]["pass"]))
    log("PP2: factorisation, largest |observed - predicted| over cells x sign of D %.4f -> %s" % (worst, out["PP2"]["hit"]))
    for k in ("by_cell", "by_sign_of_D", "by_abs_D_tercile", "by_reconstructed_mass"):
        log("     %s: %s" % (k, " | ".join("%s %.4f/%.4f (%+.1f)" % (n, v["observed"], v["predicted"], v["difference_in_binomial_errors"]) for n, v in T[k].items())))
    sim_cell = {c: float(ok2[in_range & (cell == c)].mean()) for c in G.Z_CELLS}
    # ---- Z data
    z = read_pairs(sorted(glob.glob(os.path.join(ZW, "pairs_dm?.npz"))), 60.0, 120.0)
    ref = json.load(open(ZREF, encoding="utf-8"))
    n_os, n_keep = int(z["m"].size), int(z["ok"].sum())
    w = 1.0 / G.pair_pass(p, z["pt_p"], z["eta_p"], z["pt_n"], z["eta_n"])
    core = (z["m"] >= 89.0) & (z["m"] < 93.0)
    Z = out["Z_data"] = {"opposite_sign_pairs_60_120": n_os, "kept": n_keep, "cells": {}}
    va, vg = ref["variants"]["A"], ref["variants"]["G"]
    for c in G.Z_CELLS[:5]:
        na, ng = float(va["cells"][str(c)]["N"]), float(vg["cells"][str(c)]["N"])
        sel = core & (z["cell"] == c)
        est = float(sel[z["ok"]].sum()) / float(w[sel & z["ok"]].sum())
        Z["cells"][str(c)] = {"fitted_yield_all": na, "fitted_yield_kept": ng, "kept_share_from_the_fits": ng / na, "simulation": sim_cell[c],
                              "core_89_93_counted": float((sel & z["ok"]).sum()) / float(sel.sum()), "core_89_93_table": est}
    dz = max(abs(v["kept_share_from_the_fits"] - v["simulation"]) for v in Z["cells"].values())
    out["KP1"] = {"pairs": n_os, "pass": bool(n_os == 5840185)}
    out["PP3"] = {"largest_difference_from_simulation": dz, "hit": bool(dz < 0.005)}
    log("KP1: Z data, opposite-sign pairs 60-120: %d (5,840,185 expected) -> %s ; kept %d (%.4f)" % (n_os, out["KP1"]["pass"], n_keep, n_keep / n_os))
    log("PP3: Z data, kept share per cell: " + " | ".join("%s fits %.4f sim %.4f core %.4f table %.4f" % (c, v["kept_share_from_the_fits"], v["simulation"], v["core_89_93_counted"], v["core_89_93_table"]) for c, v in Z["cells"].items()) + " -> %s" % out["PP3"]["hit"])
    # ---- onia
    u = read_pairs(sorted(glob.glob(os.path.join(DXY, "upsilon_?.npz"))), 8.0, 12.0)
    lo_b, hi_b = (8.6, 9.1), (10.6, 11.4)

    def bkg_ups(m):
        dl, dh = ((m >= lo_b[0]) & (m < lo_b[1])).sum() / (lo_b[1] - lo_b[0]), ((m >= hi_b[0]) & (m < hi_b[1])).sum() / (hi_b[1] - hi_b[0])
        xl, xh, x0 = 0.5 * sum(lo_b), 0.5 * sum(hi_b), 9.4603
        return float((dl + (dh - dl) * (x0 - xl) / (xh - xl)) * 0.36)

    U = out["Upsilon1S"] = onium_test(u, p, lambda m: np.abs(m - 9.4603) < 0.18, bkg_ups, "Y1S")
    j = read_pairs(sorted(glob.glob(os.path.join(DXY, "charm_?.npz"))), 2.6, 3.6)
    bkg_j = lambda m: float(((np.abs(m - 3.0969) >= 0.17) & (np.abs(m - 3.0969) < 0.23)).sum()) * 0.120 / 0.120
    J = out["Jpsi"] = onium_test(j, p, lambda m: np.abs(m - 3.0969) < 0.060, bkg_j, "J")
    n12 = sum(1 for v in U.values() if abs(v["observed_minus_table"]) < 0.02)
    out["PP4"] = {"classes": len(U), "within_0.02": n12, "hit": bool(n12 >= 12)}
    jneg = [v["table"] - v["observed"] for k, v in J.items() if k.endswith("D<0")]
    out["PP5"] = {"smallest_overestimate_D_lt_0": float(min(jneg)), "hit": bool(min(jneg) > 0.10)}
    for name, T2 in (("Upsilon(1S)", U), ("J/psi", J)):
        log("%s, kept share of the signal, observed / table (difference):" % name)
        for k, v in T2.items():
            log("     %-16s signal %8.0f  observed %.4f +- %.4f  table %.4f  (%+.4f)" % (k, v["signal_all"], v["observed"], v["error"], v["table"], v["observed_minus_table"]))
    log("PP4: Upsilon(1S) classes within 0.02 of the table: %d of %d -> %s" % (n12, len(U), out["PP4"]["hit"]))
    log("PP5: J/psi, D < 0, smallest overestimate by the table %.4f -> %s" % (min(jneg), out["PP5"]["hit"]))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "gt_pass.json"), "w", encoding="utf-8"), indent=1)
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

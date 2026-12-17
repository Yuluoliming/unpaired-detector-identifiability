# -*- coding: utf-8 -*-
"""The two charge orderings of the J/psi pairs: the data's signal against the model with the pass weight (probe).

Label: probe; my check (Fable), no second implementation.  Numbers not to be quoted.
Why: with the real table "both" (pass weight and direction term) the model keeps 0.92 0.81 0.90 0.80 0.81 0.69 0.83
0.58 of its window pairs per cell, while the data's signal keeps 0.93 0.83 0.92 0.82 0.86 0.75 0.93 0.71 (the
layer's fitted yield under the rule over the yield of all pairs): the model loses 1 to 19 percent more.  The pass
probability depends strongly on the ordering D = phi(mu-) - phi(mu+) (pairs with D < 0 bend towards each other
and are lost far more often), and the twelve-parameter statistics are summed over both orderings, with a width
that differs between them once the direction term is in.  So the mix of the two orderings among the kept pairs
has to be that of the data.  Two things can make the model's kept share too small:
  (a) the map is wrong for the signal (it was measured on all pairs of the peak's core, background included);
  (b) the map is right, but before the drop the data already hold more D >= 0 pairs than the model's one half
      (2026-12-04: 54.0 percent over all cells, cause not verified, the trigger is a guess).
This script separates the two: everything is split by the sign of D.

stages (env TP_ORD):
  data    CPU.  The pair files read as tp_data.py reads them; opposite-sign sums per cell, bin and ordering, for
          all pairs (stored mass) and under the rule (moved mass).  D from the stored phi.  -> tp_ordering_data.npz
  model   GPU.  One pass of the table engine at theta_ref, pass weight and term on, rows split by the sign of the
          generated D; same files, seed and draws as tables_J_both.          -> tp_ordering_model.json
  read    CPU.  The comparison, and per cell the factor on the model's D >= 0 pairs that gives the data's kept
          signal fraction, with the base numbers the model then has ("new"; the table itself is rebuilt with the
          factors inside the engine, tp_build.py variant "mix", which must give these numbers back).  -> tp_ordering.json

The data's signal per ordering: window count minus B x (the ordering's share of the background), B from the
layer's fit (layer_check for all pairs, layer_all under the rule), the share from the opposite-sign pairs of the
two control bands together (2.70 to 2.90 and 3.30 to 3.50 GeV).  The first run used the high band alone, on the
argument that the low band holds the signal's tail (9 to 17 percent of its pairs); measured afterwards: the two
bands' shares differ by 0.01 to 0.04 with the tail taken out, so the share depends on mass and the window, half-way,
is better served by both.  The factor on D >= 0 moves by at most 1.4 percent between the two choices.

Known answers (written before the first run, 2026-12-04):
  KO1  data: the two orderings add up to tp_data.npz's os_all and os_rule in every channel, cell and bin
       (largest |difference| at most 1e-9 of the channel's largest |bin|).
  KO2  model: the two orderings add up to the base numbers of tables_J_both/jtc_table.json (fw, n, mean, var,
       charge of the eight cells) to 1e-9 relative (charge: 1e-12 absolute).
  KO3  model: before the pass weight the share of D >= 0 in the window is 0.500 +- 0.010 in every cell.
Predictions (2026-12-04, before the first run; probability):
  PO1 (0.6)  (b) is the larger part: before the drop the data signal's share of D >= 0 is above 0.50 in every
             cell and above 0.60 in cells 17 and 18.
  PO2 (0.6)  the map is right per ordering: the data signal's kept share per (cell, ordering) agrees with the
             model's pass probability within 0.03 in at least 12 of the 16.
  PO3 (0.5)  reweighting the model's orderings to the data's kept signal fraction changes the model's window
             variance by less than 0.5 percent in cells 2, 3, 7, 8 and by more than 1 percent in at least one of
             cells 12, 13, 17, 18.
  PO4 (0.5)  the refit with the reweighted table (kbase4, configuration Ve) moves kappa_g1 by more than 1 of its
             errors against Vd and kappa_g0 by less than 1.
The layer's B enters the data's fraction, and B depends (weakly) on the model's share f_J, which the rebuilt table
changes.  env TP_ORD_LAYER names the layer folder under the rule (default layer_all); the factors are recomputed
with the layer built on the new share and the change is reported (kbase4's ladder says which were used).
env TP_TREF (a json with "theta_ref") moves the model pass to another point; TP_ORD_MOD is a suffix of the model
file (written by the stage model, read by the stage dtab); TP_ORD_OUT a suffix of the read and table files.
usage: env TP_ORD=data|model|read|kin|dtab [TP_MODE=smoke|real] python -B tp_ordering.py
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
STAGE = os.environ.get("TP_ORD", "read")
MODE = os.environ.get("TP_MODE", "smoke")
TAG = "_smoke" if MODE == "smoke" else ""
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
WIN, LO, HI = (2.95, 3.25), (2.70, 2.90), (3.30, 3.50)
KIN = ("one", "qv", "mass", "inv_pt_soft", "inv_pt_hard", "abs_eta_soft", "abs_eta_hard", "abs_D", "soft_is_plus")
DEDGES = np.array([-3.2, -0.5, -0.35, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.5, 3.2])
MIN_GROUP = 400.0            # a bin of the table needs this many signal pairs in the data, else it is merged inwards


def stage_data():
    import glob
    import tp_data as TD
    t0 = time.time()
    H = {k: np.zeros((2, 8, TD.N_OS, TD.NB)) for k in ("all", "rule")}
    KQ = {k: np.zeros((2, 8, 3, len(KIN))) for k in ("all", "drop", "rule")}      # (ordering, cell, region, quantity)
    DH = {k: np.zeros((8, 3, DEDGES.size - 1)) for k in ("all", "drop", "rule")}  # (cell, region, bin of the signed D)
    DH0 = {k: np.zeros((8, 3, DEDGES.size - 1)) for k in ("all", "drop", "rule")}  # the same with the bands' D as stored
    cidx = {c: j for j, c in enumerate(CELLS)}
    for p in sorted(glob.glob(os.path.join(TD.OS_SRC, "charm_*.npz"))):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        cell = np.asarray(TD.grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (np.minimum(pt1, pt2) >= TD.STEPS[0]) & (np.maximum(pt1, pt2) >= TD.STEPS[1])
        v = TD.decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mv = np.where(v["ok"], TD.mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        i1, i2 = 1.0 / pt1, 1.0 / pt2
        qv = np.where(q1 > 0, i1 - i2, i2 - i1)
        D = np.where(q1 > 0, f2 - f1, f1 - f2)                         # phi(mu-) - phi(mu+), stored
        D = (D + np.pi) % (2.0 * np.pi) - np.pi
        Dv = np.where(q1 > 0, v["f2v"] - v["f1v"], v["f1v"] - v["f2v"])
        Dv = np.where(v["ok"], (Dv + np.pi) % (2.0 * np.pi) - np.pi, D)   # the opening angle at the decay point where the pair is moved
        first_soft = pt1 < pt2
        ci = np.array([cidx.get(int(c), -1) for c in cell])
        for key, mm, dd, sel in (("all", m, D, steps), ("drop", m, D, steps & v["valid"]), ("rule", mv, Dv, steps & v["valid"])):
            for g, (a, b) in enumerate((WIN, LO, HI)):
                ss = sel & (ci >= 0) & (mm >= a) & (mm < b)
                # a band's pair stands for a window pair of mass m_t (the band mapped linearly onto the window);
                # at fixed pT the opening angle goes as the mass, so its D is scaled by m_t / m (the rule of the
                # J/psi weights of 2026-11-28, with the linear map in place of the rank map)
                scale = 1.0 if g == 0 else (WIN[0] + (mm[ss] - a) / (b - a) * (WIN[1] - WIN[0])) / mm[ss]
                for store, dv in ((DH, dd[ss] * scale), (DH0, dd[ss])):
                    ib = np.clip(np.searchsorted(DEDGES, dv, side="right") - 1, 0, DEDGES.size - 2)
                    store[key][:, g, :] += np.bincount(ci[ss] * (DEDGES.size - 1) + ib, minlength=8 * (DEDGES.size - 1)).reshape(8, -1)
        for o, so in ((0, D < 0), (1, D >= 0)):
            TD.fill(H["all"][o], cell, m, qv, steps & so)
            TD.fill(H["rule"][o], cell, mv, qv, steps & v["valid"] & so)
            for key, mm, dd, sel in (("all", m, D, steps & so), ("drop", m, D, steps & v["valid"] & so), ("rule", mv, Dv, steps & v["valid"] & so)):
                kin = (np.ones_like(m), qv, mm, 1.0 / np.minimum(pt1, pt2), 1.0 / np.maximum(pt1, pt2), np.where(first_soft, np.abs(e1), np.abs(e2)),
                       np.where(first_soft, np.abs(e2), np.abs(e1)), np.abs(dd), ((q1 > 0) == first_soft).astype(np.float64))
                for g, (a, b) in enumerate((WIN, LO, HI)):
                    ss = sel & (ci >= 0) & (mm >= a) & (mm < b)
                    for jq, col in enumerate(kin):
                        KQ[key][o, :, g, jq] += np.bincount(ci[ss], weights=col[ss], minlength=8)
        print("  %s %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    ref = np.load(os.path.join(HERE, "tp_data.npz"))
    ko1 = 0.0
    for k, rk in (("all", "os_all"), ("rule", "os_rule")):
        s, r = H[k].sum(axis=0), ref[rk]
        for a in range(r.shape[1]):
            ko1 = max(ko1, float(np.abs(s[:, a] - r[:, a]).max() / np.abs(r[:, a]).max()))
    ko1b = max(float(np.abs(KQ[k][:, :, 0, 0] - H[k][:, :, 0][:, :, (0.5 * (TD.EDGES[1:] + TD.EDGES[:-1]) > WIN[0]) & (0.5 * (TD.EDGES[1:] + TD.EDGES[:-1]) < WIN[1])].sum(axis=2)).max()) for k in ("all", "rule"))
    print("window counts of the kinematic sums against the binned ones: largest difference %.1f pairs" % ko1b)
    np.savez_compressed(os.path.join(HERE, "tp_ordering_data.npz"), edges=TD.EDGES, cells=np.array(CELLS), os_all=H["all"], os_rule=H["rule"], KO1=ko1,
                        kin_all=KQ["all"], kin_drop=KQ["drop"], kin_rule=KQ["rule"], kin_names=np.array(KIN), KO1b=ko1b,
                        d_all=DH["all"], d_drop=DH["drop"], d_rule=DH["rule"], d_edges=DEDGES,
                        d_all_unscaled=DH0["all"], d_drop_unscaled=DH0["drop"], d_rule_unscaled=DH0["rule"])
    print("KO1 largest relative difference %.2e  %s   %.0f s" % (ko1, "pass" if ko1 <= 1e-9 else "FAIL", time.time() - t0))


def stage_model():
    os.environ["JTC_MODE"] = MODE
    sys.path.insert(0, os.path.join(PROBES, "2026-12-03_tables_at_solution"))
    import jtc_build_ref as JB
    import tp_engine as TE
    TT = TE.TT
    smoke = MODE == "smoke"
    seed = 20261299 if smoke else 20261204
    n_hi, n_lo = (3, 2) if smoke else (200, 50)
    rec5 = np.load(JB.C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = JB.file_list(n_hi, n_lo)
    mult = JB.mult_for(hi, lo)
    spec = "W1.after.all"
    TE.OPT.update({"pass": True, "hist": ("t0", spec), "split": True, "dhist": DEDGES})
    TT.STATE["on"] = True
    t0 = time.time()
    if os.environ.get("TP_TREF"):                                # the tables' expansion point when it is not the builders' own
        JB.TREF = np.array(json.load(open(os.path.join(HERE, os.environ["TP_TREF"]), encoding="utf-8"))["theta_ref"], float)
    out = TE.run(TE.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, seed), {"t0": JB.TREF.copy()}, {"t0": [spec]},
                 log=lambda b, n: print("block %d, %d pairs, %.0f s" % (b, n, time.time() - t0), flush=True))
    sums = out[("t0", spec)]
    cells = list(TE.LAST["cells"])
    nc = len(cells)
    pr = TE.LAST["pass_rows"]
    rep = {"label": "probe; the model's window sums per cell and ordering at theta_ref, pass weight and term on", "mode": MODE, "seed": seed,
           "theta_ref": JB.TREF.tolist(), "cells": {}, "wall_s": time.time() - t0}
    for c in CELLS:
        i = cells.index(c)
        rep["cells"][str(c)] = {"sums": [sums[(c, 0)], sums[(c, 1)]],
                                "window_weight_before_pass": [float(pr[i, 0]), float(pr[i + nc, 0])],
                                "window_weight_after_pass": [float(pr[i, 1]), float(pr[i + nc, 1])],
                                "window_sums_w_weps_wq_wepsq_wm_wepsm": [pr[i].tolist(), pr[i + nc].tolist()],
                                "kin": [TE.LAST["kin_rows"][i].tolist(), TE.LAST["kin_rows"][i + nc].tolist()]}
    rep["kin_names"] = list(TE.KIN)
    rep["d_edges"] = DEDGES.tolist()
    rep["d_rows_before_after_pass"] = {str(c): TE.LAST["d_rows"][cells.index(c)].tolist() for c in CELLS}
    json.dump(rep, open(os.path.join(HERE, "tp_ordering_model%s%s.json" % (os.environ.get("TP_ORD_MOD", ""), TAG)), "w", encoding="utf-8"), indent=1)
    print("written, %.0f s" % (time.time() - t0))


def four(s):
    """fw, n, mean, var, charge from a dict of sums (jtc_engine.moments_of)."""
    n = s["n_win"]
    return {"fw": n / s["n_tot"], "n": n, "mean": s["sum_m"] / n, "var": s["sum_m2"] / n - (s["sum_m"] / n) ** 2, "charge": s["sum_q"] / n}


def mix(s0, s1, a0, a1):
    return four({k: a0 * s0[k] + a1 * s1[k] for k in s0})


def stage_read():
    d = np.load(os.path.join(HERE, "tp_ordering_data.npz"))
    mod = json.load(open(os.path.join(HERE, "tp_ordering_model%s.json" % TAG), encoding="utf-8"))
    tab = json.load(open(os.path.join(HERE, "tables_J_both", "jtc_table%s.json" % TAG), encoding="utf-8"))
    c = 0.5 * (d["edges"][1:] + d["edges"][:-1])
    w, lo, hi = ((c > a) & (c < b) for a, b in (WIN, LO, HI))
    lay = {"all": json.load(open(os.path.join(HERE, "layer_check", "bg_fitlayer.json"), encoding="utf-8"))["J"],
           "rule": json.load(open(os.path.join(HERE, os.environ.get("TP_ORD_LAYER", "layer_all"), "bg_fitlayer.json"), encoding="utf-8"))["J"]}
    R = {"label": "probe; the two charge orderings, data signal against the model", "cells": list(CELLS), "data": {}, "model": {}, "mix": {}}
    S = {}
    for k in ("all", "rule"):
        h = d["os_" + k][:, :, 0]                                         # (ordering, cell, bin) counts
        nw, nl, nh = h[:, :, w].sum(axis=2), h[:, :, lo].sum(axis=2), h[:, :, hi].sum(axis=2)
        B = np.array([lay[k][str(cc)]["fit"]["B"] for cc in CELLS])
        sB = np.array([lay[k][str(cc)]["fit"]["sB"] for cc in CELLS])
        bh1, bl = nh[1] / nh.sum(axis=0), nl[1] / nl.sum(axis=0)          # the pairs' share of D >= 0 in the two bands
        # both bands together.  The first run took the high band alone (the low band holds the signal's tail); the
        # two bands' shares differ by 0.01 to 0.04 also after the tail is taken out, i.e. the background's share
        # changes with mass, and the window lies between the bands (first run kept as *_first_run_high_band).
        bh = (nh[1] + nl[1]) / (nh.sum(axis=0) + nl.sum(axis=0))
        sbh = np.sqrt(bh * (1 - bh) / (nh.sum(axis=0) + nl.sum(axis=0)))
        sig = np.stack([nw[0] - B * (1 - bh), nw[1] - B * bh])
        var = np.stack([nw[0] + ((1 - bh) * sB) ** 2 + (B * sbh) ** 2, nw[1] + (bh * sB) ** 2 + (B * sbh) ** 2])
        f = sig[1] / sig.sum(axis=0)
        sf = np.sqrt((1 - f) ** 2 * var[1] + f ** 2 * var[0]) / sig.sum(axis=0)
        sig_l = np.stack([nw[0] - B * (1 - bl), nw[1] - B * bl])
        hq = d["os_" + k][:, :, 5]                                        # sum of qv per (ordering, cell, bin)
        qb_h, qb_l = hq[:, :, hi].sum(axis=2) / nh, hq[:, :, lo].sum(axis=2) / nl
        qb = 0.5 * (qb_h + qb_l)                                          # the background's mean qv per pair, mid-way between the bands
        Bo = np.stack([B * (1 - bh), B * bh])
        qs = (hq[:, :, w].sum(axis=2) - Bo * qb) / sig                    # the signal's mean qv per ordering
        qs_tot = (hq[:, :, w].sum(axis=(0, 2)) - (Bo * qb).sum(axis=0)) / sig.sum(axis=0)
        qs_tot_h = (hq[:, :, w].sum(axis=(0, 2)) - (Bo * qb_h).sum(axis=0)) / sig.sum(axis=0)
        S[k] = {"sig": sig, "var": var, "q": qs, "q_tot": qs_tot, "q_tot_high_band": qs_tot_h, "q_window": hq[:, :, w].sum(axis=(0, 2)) / nw.sum(axis=0)}
        R["data"][k] = {"window": nw.tolist(), "B": B.tolist(), "background_share_both_bands": bh.tolist(), "background_share_high_band": bh1.tolist(), "background_share_low_band": bl.tolist(),
                        "signal": sig.tolist(), "signal_share": f.tolist(), "signal_share_error": sf.tolist(),
                        "signal_share_with_the_low_band": (sig_l[1] / sig_l.sum(axis=0)).tolist(), "window_share_all_pairs": (nw[1] / nw.sum(axis=0)).tolist()}
    keep = S["rule"]["sig"] / S["all"]["sig"]
    skeep = keep * np.sqrt(S["rule"]["var"] / S["rule"]["sig"] ** 2 + S["all"]["var"] / S["all"]["sig"] ** 2 - 2 * np.minimum(S["rule"]["var"], S["all"]["var"]) / (S["rule"]["sig"] * S["all"]["sig"]))
    R["data"]["kept_share_of_the_signal"] = keep.tolist()
    R["data"]["kept_share_error_rough"] = skeep.tolist()
    R["data"]["signal_charge"] = {k: {"per_ordering": S[k]["q"].tolist(), "both": S[k]["q_tot"].tolist(), "both_with_the_high_band_only": S[k]["q_tot_high_band"].tolist(),
                                      "window_all_pairs": S[k]["q_window"].tolist()} for k in ("all", "rule")}
    ko2, ko3, rows = 0.0, 0.0, []
    for j, cc in enumerate(CELLS):
        m = mod["cells"][str(cc)]
        s0, s1 = m["sums"]
        own = mix(s0, s1, 1.0, 1.0)
        t = tab["theta0"][str(cc)]
        ko2 = max(ko2, abs(own["fw"] / t["fw"] - 1), abs(own["n"] / t["n"] - 1), abs(own["mean"] / t["mean"] - 1), abs(own["var"] / t["var"] - 1), 1e3 * abs(own["charge"] - t["charge"]))
        b0, b1 = m["window_weight_before_pass"]
        a0, a1 = m["window_weight_after_pass"]
        ko3 = max(ko3, abs(b1 / (b0 + b1) - 0.5))
        fm, fd = s1["n_win"] / (s0["n_win"] + s1["n_win"]), R["data"]["rule"]["signal_share"][j]
        r = fd / (1 - fd) * (1 - fm) / fm                                # factor on the D >= 0 ordering against the D < 0 one
        new = mix(s0, s1, 1.0, r)
        o0, o1 = four(s0), four(s1)
        p0, p1 = (np.array(v) for v in m["window_sums_w_weps_wq_wepsq_wm_wepsm"])
        qm = {"before": [p0[2] / p0[0], p1[2] / p1[0]], "after": [p0[3] / p0[1], p1[3] / p1[1]],
              "before_both": (p0[2] + p1[2]) / (p0[0] + p1[0]), "after_both": (p0[3] + p1[3]) / (p0[1] + p1[1]),
              "after_both_reweighted": (p0[3] + r * p1[3]) / (p0[1] + r * p1[1]),
              "mean_after_minus_before_MeV": 1e3 * ((p0[5] + p1[5]) / (p0[1] + p1[1]) - (p0[4] + p1[4]) / (p0[0] + p1[0]))}
        rows.append({"cell": cc, "model_share_before_pass": b1 / (b0 + b1), "model_share_kept": fm, "data_share_before_drop": R["data"]["all"]["signal_share"][j],
                     "model_charge_window": qm,
                     "data_signal_charge": {"all": [float(S["all"]["q"][0, j]), float(S["all"]["q"][1, j])], "rule": [float(S["rule"]["q"][0, j]), float(S["rule"]["q"][1, j])],
                                            "all_both": float(S["all"]["q_tot"][j]), "rule_both": float(S["rule"]["q_tot"][j])},
                     "data_share_kept": fd, "data_share_kept_error": R["data"]["rule"]["signal_share_error"][j],
                     "model_pass": [a0 / b0, a1 / b1], "data_kept": [float(keep[0, j]), float(keep[1, j])], "data_kept_error": [float(skeep[0, j]), float(skeep[1, j])],
                     "model_mean_MeV": [1e3 * o0["mean"], 1e3 * o1["mean"]], "model_var": [o0["var"], o1["var"]], "model_charge": [o0["charge"], o1["charge"]],
                     "factor_on_D_ge_0": r, "dmean_MeV": 1e3 * (new["mean"] - own["mean"]), "var_ratio": new["var"] / own["var"],
                     "dcharge": new["charge"] - own["charge"], "fw_ratio": new["fw"] / own["fw"], "new": new})
    R["rows"] = rows
    R["known_answers"] = {"KO1": float(d["KO1"]), "KO1_pass": bool(float(d["KO1"]) <= 1e-9), "KO2": ko2, "KO2_pass": bool(ko2 <= 1e-9), "KO3": ko3, "KO3_pass": bool(ko3 <= 0.010)}
    da = np.array([r["data_share_before_drop"] for r in rows])
    close = sum(abs(r["model_pass"][o] - r["data_kept"][o]) < 0.03 for r in rows for o in (0, 1))
    vr = np.array([r["var_ratio"] for r in rows])
    R["predictions"] = {"PO1": bool(np.all(da > 0.50) and np.all(da[6:] > 0.60)), "PO2": bool(close >= 12), "PO2_count": int(close),
                        "PO3": bool(np.all(np.abs(vr[:4] - 1) < 0.005) and np.any(np.abs(vr[4:] - 1) > 0.01))}
    R["layer_under_the_rule"] = os.environ.get("TP_ORD_LAYER", "layer_all")
    json.dump(R, open(os.path.join(HERE, "tp_ordering%s%s.json" % (os.environ.get("TP_ORD_OUT", ""), TAG)), "w", encoding="utf-8"), indent=1, default=float)
    f = lambda key, fmt="%7.4f", o=None: " ".join(fmt % (r[key] if o is None else r[key][o]) for r in rows)
    print("known answers " + json.dumps(R["known_answers"]))
    print("predictions " + json.dumps(R["predictions"]))
    print("cell                               " + " ".join("%7d" % cc for cc in CELLS))
    print("share of D >= 0 before the drop: data signal  " + f("data_share_before_drop") + "   model " + f("model_share_before_pass"))
    print("share of D >= 0 among the kept:  data signal  " + f("data_share_kept") + "   +- " + f("data_share_kept_error"))
    print("                                 model        " + f("model_share_kept"))
    print("kept share, D < 0:   data signal " + f("data_kept", o=0) + "  +- " + f("data_kept_error", o=0))
    print("                     model       " + f("model_pass", o=0))
    print("kept share, D >= 0:  data signal " + f("data_kept", o=1) + "  +- " + f("data_kept_error", o=1))
    print("                     model       " + f("model_pass", o=1))
    print("model, D >= 0 minus D < 0: mean [MeV] " + " ".join("%+7.3f" % (r["model_mean_MeV"][1] - r["model_mean_MeV"][0]) for r in rows))
    print("                           variance ratio " + " ".join("%7.4f" % (r["model_var"][1] / r["model_var"][0]) for r in rows))
    print("                           charge [1e-4]  " + " ".join("%+7.2f" % (1e4 * (r["model_charge"][1] - r["model_charge"][0])) for r in rows))
    e4 = lambda v: " ".join("%+7.2f" % (1e4 * x) for x in v)
    print("charge statistic [1e-4], signal, both orderings:")
    print("   data  all pairs     " + e4([r["data_signal_charge"]["all_both"] for r in rows]))
    print("   data  under the rule" + e4([r["data_signal_charge"]["rule_both"] for r in rows]))
    print("   data  rule - all    " + e4([r["data_signal_charge"]["rule_both"] - r["data_signal_charge"]["all_both"] for r in rows]))
    print("   model before pass   " + e4([r["model_charge_window"]["before_both"] for r in rows]))
    print("   model after pass    " + e4([r["model_charge_window"]["after_both"] for r in rows]))
    print("   model after - before" + e4([r["model_charge_window"]["after_both"] - r["model_charge_window"]["before_both"] for r in rows]))
    print("   model, reweighted - before" + e4([r["model_charge_window"]["after_both_reweighted"] - r["model_charge_window"]["before_both"] for r in rows]))
    for o, nm in ((0, "D < 0 "), (1, "D >= 0")):
        print("   %s data rule - all " % nm + e4([r["data_signal_charge"]["rule"][o] - r["data_signal_charge"]["all"][o] for r in rows])
              + "   model after - before " + e4([r["model_charge_window"]["after"][o] - r["model_charge_window"]["before"][o] for r in rows]))
        print("   %s data all        " % nm + e4([r["data_signal_charge"]["all"][o] for r in rows]) + "   model before         " + e4([r["model_charge_window"]["before"][o] for r in rows]))
    print("model mean, after - before pass [MeV] " + " ".join("%+7.3f" % r["model_charge_window"]["mean_after_minus_before_MeV"] for r in rows))
    print("reweighted to the data's fraction: factor on D >= 0 " + f("factor_on_D_ge_0"))
    print("   mean [MeV] " + f("dmean_MeV", "%+7.3f") + "   variance ratio " + f("var_ratio") + "   charge [1e-4] " + " ".join("%+7.2f" % (1e4 * r["dcharge"]) for r in rows))


def stage_kin():
    """The map inside one cell and ordering: kinematic means of the data's signal (all pairs; kept pairs) against
    the model's (before; after the pass weight).  Written 2026-12-04 after the first reading showed that the map
    loses 2 to 6 points too many D < 0 pairs and gives the charge statistic a shift about twice the data's.
    Prediction PK1 (0.5), before the run: for the three quantities that move the window mean (1/pT of the softer
    muon, |eta| of the softer and of the harder muon) the model's shift (after - before) has the sign of the data's
    (kept - all) and is within a factor 2 of it, in at least 36 of the 48 (cell, ordering, quantity)."""
    d = np.load(os.path.join(HERE, "tp_ordering_data.npz"))
    mod = json.load(open(os.path.join(HERE, "tp_ordering_model%s.json" % TAG), encoding="utf-8"))
    names = [str(x) for x in d["kin_names"]]
    assert names == mod["kin_names"]
    lay = {"all": json.load(open(os.path.join(HERE, "layer_check", "bg_fitlayer.json"), encoding="utf-8"))["J"],
           "rule": json.load(open(os.path.join(HERE, os.environ.get("TP_ORD_LAYER", "layer_all"), "bg_fitlayer.json"), encoding="utf-8"))["J"]}
    lay["drop"] = lay["rule"]
    sig = {}
    for k in ("all", "drop", "rule"):
        q = d["kin_" + k]                                                # (ordering, cell, region, quantity)
        B = np.array([lay[k][str(cc)]["fit"]["B"] for cc in CELLS])
        nh = q[:, :, 2, 0]
        Bo = B[None, :] * nh / nh.sum(axis=0, keepdims=True)             # the background per ordering, split as the high band
        kb = 0.5 * (q[:, :, 1, :] / q[:, :, 1, :1] + q[:, :, 2, :] / q[:, :, 2, :1])      # per-pair means of the background, mid-way between the bands
        s = q[:, :, 0, :] - Bo[:, :, None] * kb
        sig[k] = s / s[:, :, :1]
    out = {"label": "probe; kinematic means per cell and ordering, data signal against the model", "names": names, "cells": list(CELLS), "data": {k: v.tolist() for k, v in sig.items()}, "model": {}}
    mb = np.zeros((2, 8, len(names)))
    ma = np.zeros((2, 8, len(names)))
    for j, cc in enumerate(CELLS):
        for o in (0, 1):
            k2 = np.array(mod["cells"][str(cc)]["kin"][o])               # (quantity, 2)
            mb[o, j], ma[o, j] = k2[:, 0] / k2[0, 0], k2[:, 1] / k2[0, 1]
    out["model"] = {"before": mb.tolist(), "after": ma.tolist()}
    hit = tot = 0
    for jq, nm in enumerate(names):
        if nm == "one":
            continue
        sc = {"qv": 1e4, "mass": 1e3, "inv_pt_soft": 1e3, "inv_pt_hard": 1e3, "abs_eta_soft": 1e3, "abs_eta_hard": 1e3, "abs_D": 1e3, "soft_is_plus": 1e3}[nm]
        print("%s  [x %g]" % (nm, sc))
        for o, on in ((0, "D < 0 "), (1, "D >= 0")):
            dd = sc * (sig["drop"][o, :, jq] - sig["all"][o, :, jq])
            mm = sc * (ma[o, :, jq] - mb[o, :, jq])
            print("  %s  data all   " % on + " ".join("%+8.2f" % (sc * v) for v in sig["all"][o, :, jq]) + "   model before " + " ".join("%+8.2f" % (sc * v) for v in mb[o, :, jq]))
            print("  %s  data kept - all " % on + " ".join("%+7.2f" % v for v in dd) + "   model after - before " + " ".join("%+7.2f" % v for v in mm))
            if nm in ("inv_pt_soft", "abs_eta_soft", "abs_eta_hard"):
                for a, b in zip(dd, mm):
                    tot += 1
                    hit += bool(a * b > 0 and 0.5 <= b / a <= 2.0)
    out["PK1"] = {"within": hit, "of": tot, "hit": bool(hit >= 36)}
    print("PK1 %d of %d  %s" % (hit, tot, "hit" if hit >= 36 else "miss"))
    json.dump(out, open(os.path.join(HERE, "tp_ordering_kin%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def table_for(S, M, groups_edges=None):
    """One cell: S the data's signal per D bin, M the model's window weight after the pass probability per D bin.
    Bins are merged inwards (towards D = 0, each sign on its own) until every group holds MIN_GROUP signal pairs;
    the table is S / M per group, scaled so that the model's total window weight is unchanged."""
    nb = S.size
    half = nb // 2
    groups = []
    for side in (range(0, half), range(nb - 1, half - 1, -1)):            # D < 0 from the outside in, then D >= 0
        cur, gs = [], []
        for i in side:
            cur.append(i)
            if S[cur].sum() >= MIN_GROUP:
                gs.append(cur)
                cur = []
        if cur:                                                          # what is left next to zero joins the last group
            if gs:
                gs[-1] = gs[-1] + cur
            else:
                gs.append(cur)
        groups += gs
    T = np.ones(nb)
    for g in groups:
        T[g] = S[g].sum() / M[g].sum()
    T *= M.sum() / (T * M).sum()
    return T, groups


def stage_dtab():
    """The table in the signed opening angle: per cell, the data's kept signal over the model after the pass
    probability, per bin of D = phi(mu-) - phi(mu+) (data: at the decay point; model: generated).
    Known answers (written before the run, 2026-12-04):
      KT1  the two-bin table gives the factor of tp_ordering.json (D >= 0 over D < 0) to 2e-3 relative in every
           cell (not exact: the read stage splits by the stored D, this one by the D at the decay point).
      KT2  per cell the table times the model's distribution has the data's signal shares per group to 1e-12.
    Predictions (2026-12-04, before the run):
      PT1 (0.6)  in the four cells |eta| < 1.2 every group's table value lies between 0.8 and 1.25.
      PT2 (0.6)  the mean |D| of the model's D < 0 pairs after the table agrees with the data's kept signal to
                 2 mrad in every cell (it is 1 to 62 mrad off before)."""
    d = np.load(os.path.join(HERE, "tp_ordering_data.npz"))
    mod = json.load(open(os.path.join(HERE, "tp_ordering_model%s%s.json" % (os.environ.get("TP_ORD_MOD", ""), TAG)), encoding="utf-8"))
    layer = os.environ.get("TP_ORD_LAYER", "layer_all")
    SCALED = os.environ.get("TP_DSCALE", "1") == "1"       # the bands' opening angles scaled to the window's mass (the first table, tp_dtable.json, was made without)
    lay = json.load(open(os.path.join(HERE, layer, "bg_fitlayer.json"), encoding="utf-8"))["J"]
    edges = d["d_edges"]
    assert np.allclose(edges, np.array(mod["d_edges"]))
    cen = 0.5 * (np.clip(edges[1:], -0.7, 0.7) + np.clip(edges[:-1], -0.7, 0.7))
    out = {"label": "probe; the weight table in the signed opening angle, J/psi, per cell", "edges": edges.tolist(), "layer": layer, "min_group": MIN_GROUP,
           "model_file": "tp_ordering_model%s%s.json" % (os.environ.get("TP_ORD_MOD", ""), TAG), "model_theta": mod["theta_ref"],
           "bands_scaled_to_the_window_mass": SCALED,
           "T": {}, "T_two_bins": {}, "groups": {}, "detail": {}}
    kt1 = kt2 = 0.0
    try:
        fac = {int(r["cell"]): r["factor_on_D_ge_0"] for r in json.load(open(os.path.join(HERE, "tp_ordering%s.json" % TAG), encoding="utf-8"))["rows"]}
    except OSError:
        fac = {}
    for j, cc in enumerate(CELLS):
        h = d["d_rule" if SCALED else "d_rule_unscaled"][j]              # (region, bin)
        B = lay[str(cc)]["fit"]["B"]
        bands = h[1] + h[2]
        share, share_h = bands / bands.sum(), h[2] / h[2].sum()
        S, S_h = h[0] - B * share, h[0] - B * share_h
        M = np.array(mod["d_rows_before_after_pass"][str(cc)])            # (bin, 2)
        T, groups = table_for(S, M[:, 1])
        T_h, _ = table_for(S_h, M[:, 1])
        half = S.size // 2
        s2, m2 = np.array([S[:half].sum(), S[half:].sum()]), np.array([M[:half, 1].sum(), M[half:, 1].sum()])
        t2 = s2 / m2
        t2 *= m2.sum() / (t2 * m2).sum()
        if cc in fac:
            kt1 = max(kt1, abs(t2[1] / t2[0] / fac[cc] - 1.0))
        for g in groups:
            kt2 = max(kt2, abs((T[g] * M[g, 1]).sum() / M[:, 1].sum() - S[g].sum() / S.sum()))
        neg = np.arange(half)
        absd = lambda wts: float((wts[neg] * np.abs(cen[neg])).sum() / wts[neg].sum())
        out["T"][str(cc)], out["T_two_bins"][str(cc)], out["groups"][str(cc)] = T.tolist(), t2.tolist(), groups
        out["detail"][str(cc)] = {"signal": S.tolist(), "window": h[0].tolist(), "background_share_both_bands": share.tolist(), "model_before": M[:, 0].tolist(), "model_after": M[:, 1].tolist(),
                                  "T_with_the_high_band_only": T_h.tolist(), "largest_change_high_band_only": float(np.abs(T_h / T - 1).max()),
                                  "mean_absD_neg_binned_mrad": {"data": 1e3 * absd(S), "model_after": 1e3 * absd(M[:, 1]), "model_after_table": 1e3 * absd(T * M[:, 1])}}
        print("cell %2d  T " % cc + " ".join("%5.2f" % v for v in T) + "   two bins %.3f %.3f  groups %d  high band only: largest change %.3f"
              % (t2[0], t2[1], len(groups), out["detail"][str(cc)]["largest_change_high_band_only"]))
    allT = np.array([out["T"][str(cc)] for cc in CELLS[:4]])
    md = [out["detail"][str(cc)]["mean_absD_neg_binned_mrad"] for cc in CELLS]
    out["known_answers"] = {"KT1": kt1, "KT1_pass": bool(kt1 <= 2e-3), "KT2": kt2, "KT2_pass": bool(kt2 <= 1e-12),
                            "KT1_applies": bool(layer == "layer_all" and not os.environ.get("TP_ORD_MOD")),
                            "KT1_note": "KT1 compares with tp_ordering.json, made with layer_all and the model at the first expansion point; with another layer or model point it is a reported difference, not a known answer"}
    out["predictions"] = {"PT1": bool(allT.min() >= 0.8 and allT.max() <= 1.25), "PT1_range": [float(allT.min()), float(allT.max())],
                          "PT2": bool(max(abs(m["data"] - m["model_after_table"]) for m in md) <= 2.0)}
    print("mean |D| of the D < 0 pairs [mrad, bin centres]: data " + " ".join("%6.1f" % m["data"] for m in md) + "  model after pass " + " ".join("%6.1f" % m["model_after"] for m in md)
          + "  with the table " + " ".join("%6.1f" % m["model_after_table"] for m in md))
    print("known answers " + json.dumps(out["known_answers"]) + "   predictions " + json.dumps(out["predictions"]))
    json.dump(out, open(os.path.join(HERE, "tp_dtable%s%s.json" % (os.environ.get("TP_ORD_OUT", ""), TAG)), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    {"data": stage_data, "model": stage_model, "read": stage_read, "kin": stage_kin, "dtab": stage_dtab}[STAGE]()

# -*- coding: utf-8 -*-
"""J/psi data of the twelve-parameter fit under the rule (probe; CPU; data only).

Label: probe; my implementation (Fable), no second implementation.  Numbers not to be quoted.
Ziqing 2026-12-03: "挪，丢掉挪不了的" (J/psi and psi(2S) data: each muon's phi moved to the decay point, pairs
that cannot be moved dropped); 2026-12-04: "做完接着做十二参数那一边".

Asks: what the rule does to the data the twelve-parameter fit reads for the J/psi, and nothing else.
The fit reads one file, the background layer's cache.npz (probes/2026-11-29_background_layer): per cell and per
10 MeV bin of 2.60 to 3.55 GeV the sums over opposite-sign pairs
    count, sum x, x^2, x^3, x^4, sum qv, qv^2, sum x qv, x^2 qv        x = m - 3.0969, qv = 1/pT(mu+) - 1/pT(mu-)
and over same-sign pairs (count, sum x .. x^4).  This script fills the same arrays from the pair files that carry
the impact parameters (D:/otus_program_data/dimuon_dxy_v1, _ss; the same events as the old pair files) in five ways:
    os_all     every pair, stored mass                    must give back the old cache (known answer)
    os_drop    pairs kept under the rule, stored mass     separates the drop from the move
    os_rule    pairs kept under the rule, mass from the moved phi where the pair is moved      <- the rule
    ss_all     every same-sign pair, stored mass          must give back the old cache; the main template
    ss_kept    same-sign pairs with the same track requirement, stored mass                    the other template
The rule, as settled on 2026-12-04 (probes/2026-12-03_decay_point_selection): a pair is kept when both muons have
a stored impact parameter (|dxy| < 50 cm, 0 < error < 10 cm: both have a global track); each muon's phi is moved
to the decay point where |sin(phi2 - phi1)| > 1e-3 (dc_origin.decay_point; no adjustable number); a kept pair
that is not moved keeps its stored mass.  pT and eta do not change, so the cell, the trigger steps (softer muon
>= 8 GeV, harder >= 13 GeV) and qv are those of the stored pair.
A same-sign pair has no common decay point (the move is defined for an opposite-charge pair), so it can only be
kept or dropped.

Choices
  choice                                   who     reason                                      check
  same selection, cells, bins as the old   -       the fit library is not edited               KD1, KD2
  cache (bg_layer.data_hists)
  the mass range is cut on the STORED      Fable   the pair files were cut at 2.6 to 4.1 GeV   the first and last bin are outside
  mass (file), then binned in the moved             on the stored mass                          every control band and the window
  mass
  both same-sign templates written         Fable   which one the fit uses is decided in the    the fit is run with both
                                                   fit, with the reasons given there

Known answers (written before the first run, 2026-12-04):
  KD1  os_all against the old cache's os_J: per cell the total count within 2 pairs, the sum of |difference| of
       the counts over all cells and bins at most 20 (a pair changes bin only when it sits on an edge: the two
       sources' masses differ in the ninth digit), every other channel's cell total within 1e-6 relative of the
       largest |bin| of that channel.
  KD2  ss_all against the old cache's ss_J: the same lines.
  KD3  os_all, window 2.95 to 3.25, eight cells: 1,961,029 pairs exactly (kstage.json, ni_data.json).
  KD4  os_rule, window 2.95 to 3.25, eight cells: equal to the count of the same bins of ni_data.npz "Jpsi_os"
       (the interpolation's histogram under the same rule) exactly.
Predictions (written before the first run, 2026-12-04; probability):
  PD1 (0.7)  share of the window's pairs that are kept: 0.80 to 0.95 in the six cells with mean |eta| < 1.8,
             0.55 to 0.90 in cells 17 and 18.
  PD2 (0.6)  window mean mass, rule minus all: between +0.2 and +0.9 MeV in every cell (the estimate recorded on
             2026-12-03).
  PD3 (0.6)  the move alone (rule minus drop) lowers the window variance by 1 to 6 percent in cells 2, 3, 7, 8.
  PD4 (0.6)  the drop alone (drop minus all) changes the window mean by less than 0.3 MeV in every cell.
  PD5 (0.7)  the same-sign pairs kept are less than 15 percent of all in the four cells of 15 to 40 GeV and
             between 30 and 70 percent in the four cells of 8 to 15 GeV (ni_ss_what.json, another mass range).
usage: python -B tp_data.py   (TP_SMOKE=1: the first 200,000 pairs of each file; known answers not judged)
       -> tp_data.npz, tp_data.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
for _p in (os.path.join(PROBES, "2026-12-03_displaced_charmonium"), os.path.join(PROBES, "2026-11-29_background_layer"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
from otus_fastsim.anchors import cells as grid  # noqa: E402
from dc_common import mass  # noqa: E402
from dc_origin import decay_point  # noqa: E402

SMOKE = os.environ.get("TP_SMOKE", "") == "1"
TAG = "_smoke" if SMOKE else ""
OS_SRC, SS_SRC = "D:/otus_program_data/dimuon_dxy_v1", "D:/otus_program_data/dimuon_dxy_v1_ss"
OLD = os.path.join(PROBES, "2026-11-29_background_layer", "cache.npz")
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
EDGES = np.round(np.arange(2.60, 3.5501, 0.01), 2)          # bg_layer.SETUP["J"]["edges"]
NB = EDGES.size - 1
M0, WIN, STEPS = 3.0969, (2.95, 3.25), (8.0, 13.0)
N_OS, N_SS = 9, 5


def fill(h, cell, m, qv, sel):
    """bg_layer.data_hists for one set of pairs: h (8, channels, NB)."""
    s = sel & (m >= EDGES[0]) & (m < EDGES[-1])
    ci = np.full(cell.size, -1, dtype=np.int64)
    for j, c in enumerate(CELLS):
        ci[cell == c] = j
    s = s & (ci >= 0)
    ib = np.clip(np.searchsorted(EDGES, m[s], side="right") - 1, 0, NB - 1)
    idx = ci[s] * NB + ib
    x = m[s] - M0
    feats = [np.ones_like(x), x, x ** 2, x ** 3, x ** 4]
    if h.shape[1] == N_OS:
        q = qv[s]
        feats += [q, q * q, x * q, x * x * q]
    for a, w in enumerate(feats):
        h[:, a, :] += np.bincount(idx, weights=w, minlength=len(CELLS) * NB).reshape(len(CELLS), NB)


def window_numbers(h):
    """Per cell: count, mean mass, unbiased variance, mean qv inside the window (kfit.data_four)."""
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    w = (c > WIN[0]) & (c < WIN[1])
    n, s1, s2, q1 = (h[:, k, w].sum(axis=1) for k in (0, 1, 2, 5))
    return {"n": n, "mean": M0 + s1 / n, "var": (s2 - s1 * s1 / n) / np.maximum(n - 1.0, 1.0), "charge": q1 / n}


def main():
    t0 = time.time()
    H = {"os_all": np.zeros((8, N_OS, NB)), "os_drop": np.zeros((8, N_OS, NB)), "os_rule": np.zeros((8, N_OS, NB)),
         "ss_all": np.zeros((8, N_SS, NB)), "ss_kept": np.zeros((8, N_SS, NB))}
    count = {"os": {}, "ss": {}}
    for p in sorted(glob.glob(os.path.join(OS_SRC, "charm_*.npz"))):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k][:200_000] if SMOKE else d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (np.minimum(pt1, pt2) >= STEPS[0]) & (np.maximum(pt1, pt2) >= STEPS[1])
        v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mv = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        i1, i2 = 1.0 / pt1, 1.0 / pt2
        qv = np.where(q1 > 0, i1 - i2, i2 - i1)
        fill(H["os_all"], cell, m, qv, steps)
        fill(H["os_drop"], cell, m, qv, steps & v["valid"])
        fill(H["os_rule"], cell, mv, qv, steps & v["valid"])
        count["os"][os.path.basename(p)] = {"read": int(m.size), "kept": int(v["valid"].sum()), "moved": int(v["ok"].sum())}
        print("  %s %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    for p in sorted(glob.glob(os.path.join(SS_SRC, "charm_*.npz"))):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k][:200_000] if SMOKE else d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (np.minimum(pt1, pt2) >= STEPS[0]) & (np.maximum(pt1, pt2) >= STEPS[1])
        valid = (np.abs(r1) < 50.0) & (np.abs(r2) < 50.0) & (s1 > 0.0) & (s1 < 10.0) & (s2 > 0.0) & (s2 < 10.0)
        fill(H["ss_all"], cell, m, None, steps)
        fill(H["ss_kept"], cell, m, None, steps & valid)
        count["ss"][os.path.basename(p)] = {"read": int(m.size), "kept": int(valid.sum())}
    np.savez_compressed(os.path.join(HERE, "tp_data%s.npz" % TAG), edges=EDGES, cells=np.array(CELLS), **H)
    # ---------------------------------------------------------------- known answers
    old = np.load(OLD)
    K = {}

    def against(new, ref):
        dc = np.abs(new[:, 0] - ref[:, 0])
        other = max(float(np.abs(new[:, a].sum(axis=1) - ref[:, a].sum(axis=1)).max() / np.abs(ref[:, a]).max()) for a in range(1, ref.shape[1]))
        r = {"largest_cell_total_difference": float(np.abs(new[:, 0].sum(axis=1) - ref[:, 0].sum(axis=1)).max()), "sum_abs_count_difference": float(dc.sum()),
             "largest_relative_difference_other_channels": other}
        r["pass"] = bool(r["largest_cell_total_difference"] <= 2 and r["sum_abs_count_difference"] <= 20 and other < 1e-6)
        return r

    K["KD1"], K["KD2"] = against(H["os_all"], old["os_J"]), against(H["ss_all"], old["ss_J"])
    W = {k: window_numbers(H[k]) for k in ("os_all", "os_drop", "os_rule")}
    n_all = int(round(W["os_all"]["n"].sum()))
    K["KD3"] = {"count": n_all, "expected": 1961029, "pass": bool(n_all == 1961029)}
    ni = np.load(os.path.join(PROBES, "2026-12-04_network_interpolation", "ni_data.npz"))["Jpsi_os"]         # (20 cells, pair-pT bins, 5 MeV bins of 2.70-3.50)
    ed5 = np.linspace(2.70, 3.50, 161)
    c5 = 0.5 * (ed5[1:] + ed5[:-1])
    n_ni = float(sum(ni[c][:, (c5 > WIN[0]) & (c5 < WIN[1])].sum() for c in CELLS))
    n_rule = float(W["os_rule"]["n"].sum())
    K["KD4"] = {"count": n_rule, "interpolation": n_ni, "pass": bool(n_rule == n_ni)}
    # ---------------------------------------------------------------- readings and predictions
    a, dr, ru = W["os_all"], W["os_drop"], W["os_rule"]
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    w = (c > WIN[0]) & (c < WIN[1])
    ss_all, ss_kept = H["ss_all"][:, 0].sum(axis=1), H["ss_kept"][:, 0].sum(axis=1)
    read = {"cells": list(CELLS), "window_pairs_all": a["n"].tolist(), "window_pairs_kept": ru["n"].tolist(), "kept_share": (ru["n"] / a["n"]).tolist(),
            "mean_all_GeV": a["mean"].tolist(), "mean_rule_minus_all_MeV": (1e3 * (ru["mean"] - a["mean"])).tolist(),
            "mean_drop_minus_all_MeV": (1e3 * (dr["mean"] - a["mean"])).tolist(), "mean_rule_minus_drop_MeV": (1e3 * (ru["mean"] - dr["mean"])).tolist(),
            "mean_error_all_MeV": (1e3 * np.sqrt(a["var"] / a["n"])).tolist(),
            "var_all": a["var"].tolist(), "var_rule_over_all": (ru["var"] / a["var"]).tolist(), "var_drop_over_all": (dr["var"] / a["var"]).tolist(),
            "var_rule_over_drop": (ru["var"] / dr["var"]).tolist(),
            "charge_all": a["charge"].tolist(), "charge_rule": ru["charge"].tolist(), "charge_drop": dr["charge"].tolist(),
            "same_sign_all": ss_all.tolist(), "same_sign_kept": ss_kept.tolist(), "same_sign_kept_share": (ss_kept / ss_all).tolist(),
            "same_sign_window_all": H["ss_all"][:, 0, w].sum(axis=1).tolist(), "same_sign_window_kept": H["ss_kept"][:, 0, w].sum(axis=1).tolist()}
    ks, dm, vr, dd, sk = (np.array(read[k]) for k in ("kept_share", "mean_rule_minus_all_MeV", "var_rule_over_drop", "mean_drop_minus_all_MeV", "same_sign_kept_share"))
    P = {"PD1": bool(np.all((ks[:6] >= 0.80) & (ks[:6] <= 0.95)) and np.all((ks[6:] >= 0.55) & (ks[6:] <= 0.90))),
         "PD2": bool(np.all((dm >= 0.2) & (dm <= 0.9))),
         "PD3": bool(np.all((1.0 - vr[:4] >= 0.01) & (1.0 - vr[:4] <= 0.06))),
         "PD4": bool(np.all(np.abs(dd) < 0.3)),
         "PD5": bool(np.all(sk[1::2] < 0.15) and np.all((sk[0::2] >= 0.30) & (sk[0::2] <= 0.70)))}
    out = {"label": "probe; data only; numbers not to be quoted", "smoke": SMOKE, "pairs": count, "known_answers": K, "readings": read, "predictions": P, "wall_s": time.time() - t0}
    json.dump(out, open(os.path.join(HERE, "tp_data%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    print("known answers: " + json.dumps(K))
    print("predictions: " + json.dumps(P))
    f = lambda v, s="%.3f": " ".join(s % x for x in v)
    print("cells                     " + " ".join("%6d" % x for x in CELLS))
    print("kept share of the window  " + f(ks, "%6.3f"))
    print("mean, rule - all [MeV]    " + f(dm, "%+6.3f") + "   (error of the mean, all: " + f(read["mean_error_all_MeV"], "%.3f") + ")")
    print("mean, drop - all [MeV]    " + f(dd, "%+6.3f"))
    print("mean, rule - drop [MeV]   " + f(read["mean_rule_minus_drop_MeV"], "%+6.3f"))
    print("variance, rule / all      " + f(read["var_rule_over_all"], "%6.4f"))
    print("variance, drop / all      " + f(read["var_drop_over_all"], "%6.4f"))
    print("variance, rule / drop     " + f(vr, "%6.4f"))
    print("charge all  [1e-4]        " + f(1e4 * np.array(read["charge_all"]), "%+6.2f"))
    print("charge rule [1e-4]        " + f(1e4 * np.array(read["charge_rule"]), "%+6.2f"))
    print("same sign kept / all      " + f(sk, "%6.3f") + "   (all: " + " ".join("%d" % x for x in ss_all) + ")")
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

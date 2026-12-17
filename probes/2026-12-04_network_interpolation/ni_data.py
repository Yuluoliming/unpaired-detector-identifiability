# -*- coding: utf-8 -*-
"""Data histograms for the interpolation with the network alone, and the pass rate of the peaks (probe; CPU; data only).

Label: probe; my check (Fable), no second implementation.  Numbers not to be quoted.

What changes against ho_data.py of 2026-12-03 (same selection, same cells, same bins):
  J/psi and psi(2S) regions, opposite sign   the settled rule (Ziqing 2026-12-03, ds_rule.py / ds_data.py): a pair is
        kept when both muons have a stored impact parameter (|dxy| < 50 cm, 0 < error < 10 cm); each muon's phi is
        moved to the decay point (where |sin(dphi)| > 1e-3) and the mass and the pair pT are taken from the moved phi.
  J/psi and psi(2S) regions, same sign       (my choice) kept under the same track requirement, NOT moved.
        reason   the same-sign spectrum is the shape of the background in the fit; the opposite-sign background that
                 is left after the drop passed the track requirement, so its stand-in has to pass it as well.  The
                 move is defined by a common decay point of an opposite-charge pair (dc_origin.decay_point takes one
                 charge for the pair); a same-sign pair has none.
        effect   measured in ni_fit.py: the fits repeated with the same-sign template without the requirement.
  Upsilon and Z regions                      copied unchanged from ho_data.npz (prompt decays; the decision is for the
        J/psi and the psi(2S); pass fractions 0.950 and 0.967).
The histograms without the rule ("_all": every pair, stored phi) are written next to them; they must give back
ho_data.npz (known answer KX3).

The pass rate of the peak alone.  The model has to lose the same pairs as the data.  For the J/psi the map of
ds_pass.py is used (a function of D, 1/pT+, 1/pT-, eta+, eta-); it does not carry over to another resonance
(ds_pass.json: psi(2S) peak 0.874 observed, 0.850 from the J/psi map).  Here the pass rate of each peak is counted
on the peak's own pairs: (kept in the core - kept in the two side bands) / (all in the core - all in the side
bands), by the sign of D = phi(mu-) - phi(mu+) (stored directions) and by cell.
    J/psi     core |m - 3.0969| < 0.060, side bands 0.17 to 0.23 on each side (ds_pass.py)
    psi(2S)   the same three numbers times 3.6861 / 3.0969 (the resolution in mass grows with the mass at fixed muons)
The mass of the classification is the moved one where the pair is moved, the stored one otherwise (as ds_data.py).
The rate used for a cell (my rule): the cell's own rate when its error is at most 0.03, otherwise the rate of its |eta|
row (the two pT cells together); clipped to [0, 1].  0.03 is where the error of a rate reaches the size of the
differences between the J/psi's and the psi(2S)'s rates in the well-measured cells (0.01 to 0.05, first run of this
script); the effect of the whole table on the fits is measured in ni_fit.py against "no pass weight at all".

Known answers (written before the run, 2026-12-04):
  KX1  same sign, J/psi hard window 2.95 to 3.25, steps, eight cells, every pair: the count equals ho_data_count.json
       "Jpsi_window_SS" (the pair files dimuon_pairs_ss_v1) exactly.
  KX2  opposite sign, the same window, every pair: 1,961,029 exactly.
  KX3  the "_all" histograms against ho_data.npz, J/psi and psi(2S), both signs: totals within 2 pairs and the sum of
       |difference| over the bins at most 40 (the two sources' masses differ in the ninth digit; a pair changes bin
       only when it sits on an edge: about 4 pairs expected in 3 million for the mass, 1 for the pair pT).
  KX4  J/psi, pass rate of the peak alone above the steps, all eta, no cell cut: equal to ds_data.json
       peak_alone.all_eta.pass_fraction to 1e-12.
usage: python -B ni_data.py  ->  ni_data.npz, ni_data.json, ni_pass_table.json
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
HO = os.path.join(PROBES, "2026-12-03_heldout_interpolation")
for _p in (HO, os.path.join(PROBES, "2026-12-03_displaced_charmonium")):
    sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
import ho_common as H  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402
from dc_common import mass  # noqa: E402
from dc_origin import decay_point  # noqa: E402

OS_SRC, SS_SRC = "D:/otus_program_data/dimuon_dxy_v1", "D:/otus_program_data/dimuon_dxy_v1_ss"
RATIO = H.POLES["psi2S"] / H.POLES["Jpsi"]
PEAK = {"Jpsi": {"m0": H.POLES["Jpsi"], "core": 0.060, "band": (0.17, 0.23)},
        "psi2S": {"m0": H.POLES["psi2S"], "core": 0.060 * RATIO, "band": (0.17 * RATIO, 0.23 * RATIO)}}
CHARM = ("Jpsi", "psi2S")
CELLS = list(H.ONIA_CELLS)
ERR_MAX = 0.03                          # a cell's own pass rate is used when its error is at most this (see the docstring)
wrap = lambda a: (a + math.pi) % (2.0 * math.pi) - math.pi


def fill(h, reg, cell, ptpair, m, sel):
    ed = H.edges(reg)
    s = sel & (m >= ed[0]) & (m < ed[-1]) & np.isin(cell, CELLS)
    if not s.any():
        return
    ipt = np.clip(np.searchsorted(H.PTE, ptpair[s], side="right") - 1, 0, H.NPT - 1)
    ib = np.clip(np.searchsorted(ed, m[s], side="right") - 1, 0, ed.size - 2)
    np.add.at(h, (cell[s], ipt, ib), 1.0)


def main():
    t0 = time.time()
    out = {}
    for reg in CHARM:
        nb = H.edges(reg).size - 1
        for k in ("os", "ss", "os_all", "ss_all"):
            out["%s_%s" % (reg, k)] = np.zeros((20, H.NPT, nb))
    count = {"Jpsi_window_OS": 0, "Jpsi_window_SS": 0, "os_pairs": {}, "ss_pairs": {}}
    # pass-rate counts: [resonance][cell index 0..7 or 8 = no cell cut][sign 0: D < 0, 1: D > 0] -> (all core, all bands, kept core, kept bands)
    acc = {r: np.zeros((9, 2, 4)) for r in CHARM}
    for p in sorted(glob.glob(os.path.join(OS_SRC, "charm_*.npz"))):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mc = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        pt_st = np.hypot(pt1 * np.cos(f1) + pt2 * np.cos(f2), pt1 * np.sin(f1) + pt2 * np.sin(f2))
        pt_mv = np.hypot(pt1 * np.cos(v["f1v"]) + pt2 * np.cos(v["f2v"]), pt1 * np.sin(v["f1v"]) + pt2 * np.sin(v["f2v"]))
        for reg in CHARM:
            fill(out[reg + "_os"], reg, cell, pt_mv, mc, steps & v["valid"])
            fill(out[reg + "_os_all"], reg, cell, pt_st, m, steps)
        count["Jpsi_window_OS"] += int((steps & np.isin(cell, CELLS) & (m >= 2.95) & (m < 3.25)).sum())
        count["os_pairs"][os.path.basename(p)] = {"read": int(m.size), "above_steps_in_a_cell": int(steps.sum()), "kept": int((steps & v["valid"]).sum()),
                                                  "moved": int((steps & v["ok"]).sum())}
        pos1 = q1 > 0
        D = wrap(np.where(pos1, f2, f1) - np.where(pos1, f1, f2))
        sg = (D > 0).astype(int)
        steps_nocell = (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        for r, c in PEAK.items():
            xa = np.abs(mc - c["m0"])
            core, band = xa < c["core"], (xa >= c["band"][0]) & (xa < c["band"][1])
            for ci in range(9):
                base = steps_nocell if ci == 8 else (steps & (cell == CELLS[ci]))
                for s in (0, 1):
                    q = base & (sg == s)
                    acc[r][ci, s] += [float((core & q).sum()), float((band & q).sum()), float((core & q & v["valid"]).sum()), float((band & q & v["valid"]).sum())]
        print("  %s: %.0f s" % (os.path.basename(p), time.time() - t0), flush=True)
    for p in sorted(glob.glob(os.path.join(SS_SRC, "charm_*.npz"))):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        valid = (np.abs(r1) < 50.0) & (np.abs(r2) < 50.0) & (s1 > 0.0) & (s1 < 10.0) & (s2 > 0.0) & (s2 < 10.0)
        pt_st = np.hypot(pt1 * np.cos(f1) + pt2 * np.cos(f2), pt1 * np.sin(f1) + pt2 * np.sin(f2))
        for reg in CHARM:
            fill(out[reg + "_ss"], reg, cell, pt_st, m, steps & valid)
            fill(out[reg + "_ss_all"], reg, cell, pt_st, m, steps)
        count["Jpsi_window_SS"] += int((steps & np.isin(cell, CELLS) & (m >= 2.95) & (m < 3.25)).sum())
        count["ss_pairs"][os.path.basename(p)] = {"read": int(m.size), "above_steps_in_a_cell": int(steps.sum()), "kept": int((steps & valid).sum())}
    ref = np.load(os.path.join(HO, "ho_data.npz"))
    for k in ("Ups_os", "Ups_ss", "Z_os", "Z_ss"):
        out[k] = ref[k]
    np.savez_compressed(os.path.join(HERE, "ni_data.npz"), **out)
    # ---- known answers
    K = {}
    old = json.load(open(os.path.join(HO, "ho_data_count.json"), encoding="utf-8"))
    K["KX1"] = {"count": count["Jpsi_window_SS"], "expected": int(old["Jpsi_window_SS"]), "pass": bool(count["Jpsi_window_SS"] == int(old["Jpsi_window_SS"]))}
    K["KX2"] = {"count": count["Jpsi_window_OS"], "expected": 1961029, "pass": bool(count["Jpsi_window_OS"] == 1961029)}
    kx3 = {}
    for reg in CHARM:
        for sign in ("os", "ss"):
            a, b = out["%s_%s_all" % (reg, sign)], ref["%s_%s" % (reg, sign)]
            kx3["%s_%s" % (reg, sign)] = {"total": float(a.sum()), "total_2026-12-03": float(b.sum()), "sum_abs_difference": float(np.abs(a - b).sum())}
    K["KX3"] = dict(kx3, **{"pass": bool(all(abs(v["total"] - v["total_2026-12-03"]) <= 2 and v["sum_abs_difference"] <= 40 for v in kx3.values()))})
    dsd = json.load(open(os.path.join(PROBES, "2026-12-03_decay_point_selection", "ds_data.json"), encoding="utf-8"))["peak_alone"]["all_eta"]["pass_fraction"]
    aj = acc["Jpsi"][8].sum(axis=0)
    fj = (aj[2] - aj[3]) / (aj[0] - aj[1])
    K["KX4"] = {"pass_fraction": float(fj), "ds_data": dsd, "pass": bool(abs(fj - dsd) < 1e-12)}
    # ---- the pass table
    table = {"what": "pass rate of the peak alone = (kept in the core - kept in the side bands) / (all in the core - all in the side bands); "
                     "by cell and by the sign of D = phi(mu-) - phi(mu+) of the stored directions; pairs above the steps",
             "error": "kept and lost pairs of the peak are independent: var(S_kept) = kept core + kept bands, var(S_lost) likewise; "
                      "var(rate) = (S_lost^2 var(S_kept) + S_kept^2 var(S_lost)) / (S_kept + S_lost)^4",
             "rule_for_the_rate_used": "the cell's own rate when its error is at most %.2f, otherwise the rate of the cell's |eta| row (its two pT cells together); clipped to [0, 1]" % ERR_MAX,
             "peak_definitions": PEAK, "cells": CELLS, "resonances": {}}

    def rate_of(a):
        """a (..., 4) = all core, all bands, kept core, kept bands -> signal pairs, rate, error."""
        sk, sl = a[..., 2] - a[..., 3], (a[..., 0] - a[..., 2]) - (a[..., 1] - a[..., 3])
        vk, vl = a[..., 2] + a[..., 3], (a[..., 0] - a[..., 2]) + (a[..., 1] - a[..., 3])
        tot = sk + sl
        return tot, sk / tot, np.sqrt(sl ** 2 * vk + sk ** 2 * vl) / tot ** 2

    for r in CHARM:
        a = acc[r]
        n, rate, err = rate_of(a)
        rows = a[:8].reshape(4, 2, 2, 4).sum(axis=1)                                    # the two pT cells of an |eta| row together
        nr, rr, er = rate_of(rows)
        used = np.where(err[:8] <= ERR_MAX, rate[:8], np.repeat(rr, 2, axis=0))
        used = np.clip(used, 0.0, 1.0)
        nt, rt, et = rate_of(a.sum(axis=1))
        n8, r8, e8 = rate_of(a[:8].sum(axis=(0, 1)))
        table["resonances"][r] = {"rate_D_negative_by_cell": rate[:8, 0].tolist(), "rate_D_positive_by_cell": rate[:8, 1].tolist(),
                                  "error_D_negative_by_cell": err[:8, 0].tolist(), "error_D_positive_by_cell": err[:8, 1].tolist(),
                                  "signal_pairs_D_negative_by_cell": n[:8, 0].tolist(), "signal_pairs_D_positive_by_cell": n[:8, 1].tolist(),
                                  "rate_by_eta_row": {"D_negative": rr[:, 0].tolist(), "D_positive": rr[:, 1].tolist(), "error_D_negative": er[:, 0].tolist(), "error_D_positive": er[:, 1].tolist()},
                                  "used_D_negative_by_cell": used[:, 0].tolist(), "used_D_positive_by_cell": used[:, 1].tolist(),
                                  "cells_taking_the_row_rate": {"D_negative": [CELLS[i] for i in range(8) if err[i, 0] > ERR_MAX], "D_positive": [CELLS[i] for i in range(8) if err[i, 1] > ERR_MAX]},
                                  "no_cell_cut": {"rate_D_negative": float(rate[8, 0]), "rate_D_positive": float(rate[8, 1]), "rate": float(rt[8]), "error": float(et[8]),
                                                  "signal_pairs": float(nt[8]), "share_D_positive_before": float(n[8, 1] / nt[8]),
                                                  "share_D_positive_kept": float(n[8, 1] * rate[8, 1] / (nt[8] * rt[8]))},
                                  "eight_cells": {"rate": float(r8), "error": float(e8), "signal_pairs": float(n8),
                                                  "background_share_of_the_core": float(1.0 - n8 / a[:8, :, 0].sum())}}
    json.dump(table, open(os.path.join(HERE, "ni_pass_table.json"), "w", encoding="utf-8"), indent=1)
    rep = {"label": "probe; data only", "counts": count, "known_answers": K,
           "totals": {k: float(v.sum()) for k, v in out.items()}, "wall_s": time.time() - t0}
    json.dump(rep, open(os.path.join(HERE, "ni_data.json"), "w", encoding="utf-8"), indent=1)
    print("known answers: " + json.dumps(K))
    for k in sorted(out):
        print("%-14s %.0f" % (k, out[k].sum()))
    for r in CHARM:
        t = table["resonances"][r]
        print("%s pass rate of the peak: D < 0 by cell %s | D > 0 by cell %s" % (r, " ".join("%.3f" % x for x in t["rate_D_negative_by_cell"]), " ".join("%.3f" % x for x in t["rate_D_positive_by_cell"])))
        print("   errors: D < 0 %s | D > 0 %s" % (" ".join("%.3f" % x for x in t["error_D_negative_by_cell"]), " ".join("%.3f" % x for x in t["error_D_positive_by_cell"])))
        print("   used:   D < 0 %s | D > 0 %s | cells taking the row's rate %s" % (" ".join("%.3f" % x for x in t["used_D_negative_by_cell"]), " ".join("%.3f" % x for x in t["used_D_positive_by_cell"]), json.dumps(t["cells_taking_the_row_rate"])))
        print("   no cell cut: %s" % json.dumps(t["no_cell_cut"]))
        print("   eight cells: %s" % json.dumps(t["eight_cells"]))
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

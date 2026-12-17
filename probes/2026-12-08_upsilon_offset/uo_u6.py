# -*- coding: utf-8 -*-
"""U6 of the Upsilon-offset probe: delta in subsets (probe; one implementation; sandbox numbers).
Label: probe; one implementation; sandbox numbers.  Written 2026-12-08, before the first run.  Run because U1 to U5 did not explain
more than half of +1.11 (requester's rule).

Splits (applied to data AND model on the same variable; each class is fitted on its own with the whole stored procedure,
pair-pT weights re-derived inside each class; the Upsilon uses its three lines, the J/psi its "rule, SS all" fit):
  dphi    opening angle in phi |wrap(phi1 - phi2)|, three equal-count classes: per cell, terciles of the OS data pairs of that
          cell (the whole fit range); the same cell edges on the model's |D'| = arccos(cos D')
  sign    sign of D = wrap(phi(mu-) - phi(mu+)): two classes D > 0, D < 0.  The same-sign background template is NOT split (a
          same-sign pair has no mu-/mu+): it is the same all-pairs template in both classes
  softpt  softer-muon pT in [8, 10), [10, 13), [13, inf) GeV
          (the same-sign template is split on the same variables for dphi and softpt)
J/psi data under the rule of 2026-12-03 (phi moved to the decay point, pairs that cannot be moved dropped), as ni_data.py; the
class variables of the J/psi data use the moved phi where the pair is moved.  The model's opening angle is the reconstructed
(stored-direction) one.  Model pairs from uo_dump.py (cos and sin of the pair's final angle; sign = sign of sin).
Known answers (written before the run):
  U6-KA1  the class histograms sum to the unsplit ones: data (Upsilon OS, SS; J/psi OS, SS all) equal ho_data.npz / ni_data.npz
          bin by bin (sum of absolute differences below 1e-6 of the total; classes with the same-sign template unsplit excluded);
          model templates (dump classes) sum to the stored template N to 1e-9 of the largest bin.
  U6-KA2  the unsplit fits through this script's path (all-ones class) reproduce the stored Upsilon and J/psi combined delta, s to
          0.01 (1e-4) and 1e-4.
Predictions (requester's, copied verbatim; see uo_fit.py for all)
PU-g: after U1 to U5 more than half of +1.11 is still unexplained (0.55).
usage: python -B uo_u6.py -> uo_u6_results.json
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(C_PROBES := os.path.dirname(HERE), "2026-12-03_displaced_charmonium"))
import uo_common as C  # noqa: E402
from dc_common import mass  # noqa: E402
from dc_origin import decay_point  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

H, HF = C.H, C.HF
sys.stdout.reconfigure(encoding="utf-8")
NW = int(os.environ.get("UO_WORKERS", "12"))
CELLS = list(C.CELLS)
wrap = lambda a: (a + math.pi) % (2.0 * math.pi) - math.pi
SOFT_EDGES = np.array([8.0, 10.0, 13.0, 1e9])


def charm_events():
    """OS (rule) and SS (all) events of the J/psi region with class variables."""
    out = {"os": {k: [] for k in ("cell", "m", "ptpair", "dphi", "sgn", "soft")}, "ss": {k: [] for k in ("cell", "m", "ptpair", "dphi", "soft")}}
    ed = H.edges("Jpsi")
    for tag in ("B", "C"):
        with np.load("D:/otus_program_data/dimuon_dxy_v1/charm_%s.npz" % tag) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mc = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        p1, p2 = np.where(v["ok"], v["f1v"], f1), np.where(v["ok"], v["f2v"], f2)
        pt_mv = np.hypot(pt1 * np.cos(p1) + pt2 * np.cos(p2), pt1 * np.sin(p1) + pt2 * np.sin(p2))
        sel = steps & v["valid"] & np.isin(cell, CELLS) & (mc >= ed[0]) & (mc < ed[-1])
        phim, phip = np.where(q1 < 0, p1, p2), np.where(q1 < 0, p2, p1)
        D = wrap(phim - phip)
        for k, a in (("cell", cell), ("m", mc), ("ptpair", pt_mv), ("dphi", np.abs(wrap(p1 - p2))), ("sgn", D), ("soft", np.minimum(pt1, pt2))):
            out["os"][k].append(a[sel])
    for tag in ("B", "C"):
        with np.load("D:/otus_program_data/dimuon_dxy_v1_ss/charm_%s.npz" % tag) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        pt_st = np.hypot(pt1 * np.cos(f1) + pt2 * np.cos(f2), pt1 * np.sin(f1) + pt2 * np.sin(f2))
        sel = steps & np.isin(cell, CELLS) & (m >= ed[0]) & (m < ed[-1])
        for k, a in (("cell", cell), ("m", m), ("ptpair", pt_st), ("dphi", np.abs(wrap(f1 - f2))), ("soft", np.minimum(pt1, pt2))):
            out["ss"][k].append(a[sel])
    return {s: {k: np.concatenate(v) for k, v in dd.items()} for s, dd in out.items()}


def ups_events():
    ev = np.load(os.path.join(C.CACHE_UO, "ups_events.npz"))
    out = {}
    for k in ("os", "ss"):
        g = lambda c: ev["%s_%s" % (k, c)]
        d = {"cell": g("cell"), "m": g("m"), "ptpair": g("ptpair"), "dphi": np.abs(wrap(g("phi1") - g("phi2"))), "soft": np.minimum(g("pt1"), g("pt2"))}
        if k == "os":
            q1 = g("q1")
            d["sgn"] = wrap(np.where(q1 < 0, g("phi1"), g("phi2")) - np.where(q1 < 0, g("phi2"), g("phi1")))
        out[k] = d
    return out


def dhist(d, mask, region):
    ed = H.edges(region)
    s = mask
    ipt = np.clip(np.searchsorted(H.PTE, d["ptpair"][s], side="right") - 1, 0, H.NPT - 1)
    ib = np.clip(np.searchsorted(ed, d["m"][s], side="right") - 1, 0, ed.size - 2)
    h = np.zeros((20, H.NPT, ed.size - 1))
    np.add.at(h, (d["cell"][s].astype(int), ipt, ib), 1.0)
    return h


def mhist(D, w, nrow, nf, ed):
    ipt = np.clip(np.searchsorted(H.PTE, D["ptp"], side="right") - 1, 0, H.NPT - 1)
    im = np.clip(np.searchsorted(ed, D["mrec"], side="right") - 1, 0, nf - 1)
    flat = (D["b"].astype(np.int64) * H.NPT + ipt) * nf + im
    n = nrow * H.NPT * nf
    return np.stack([np.bincount(flat, weights=w, minlength=n).reshape(nrow, H.NPT, nf), np.bincount(flat, weights=w * w, minlength=n).reshape(nrow, H.NPT, nf)])


def class_masks(split, ev, mod, cells_list, edges3):
    """Boolean masks per class for the data OS, SS and the model pairs (dict line -> mask) ."""
    if split == "all":
        return [("all", np.ones(ev["os"]["m"].size, bool), np.ones(ev["ss"]["m"].size, bool), "all")]
    out = []
    ncl = 3 if split in ("dphi", "softpt") else 2
    for k in range(ncl):
        def cls(d, is_model):
            if split == "dphi":
                v = np.arccos(np.clip(d["cosd"], -1, 1)) if is_model else d["dphi"]
                cc = (np.array(cells_list)[d["b"].astype(int)]) if is_model else d["cell"]
                e = np.array([edges3[int(c)] for c in range(20)] if False else [edges3.get(c, (0, 0)) for c in range(20)])
                lo, hi = e[cc, 0], e[cc, 1]
                return np.where(v < lo, 0, np.where(v < hi, 1, 2)) == k
            if split == "softpt":
                v = np.minimum(d["pp"], d["pn"]) if is_model else d["soft"]
                return (np.digitize(v, SOFT_EDGES) - 1) == k
            if split == "sign":
                v = d["sind"] if is_model else d["sgn"]
                return (v > 0) == (k == 0)
        out.append((["D>0", "D<0"][k] if split == "sign" else "class %d" % k, cls(ev["os"], False),
                    np.ones(ev["ss"]["m"].size, bool) if split == "sign" else cls(ev["ss"], False), k))
    return out


def run_resonance(ex, name, region, lines, ev, osall, ssall, M, dumps, weight_pt, stored):
    res = {"splits": {}}
    cells_list = [int(c) for c in M[lines[0]]["cells"]]
    ed = H.edges(region, fine=True)
    nf, nrow = ed.size - 1, len(cells_list)
    # tercile edges per cell on the OS data pairs of the cell
    edges3 = {}
    for c in CELLS:
        v = ev["os"]["dphi"][ev["os"]["cell"] == c]
        edges3[c] = tuple(float(a) for a in np.quantile(v, [1 / 3, 2 / 3]))
    res["dphi_tercile_edges_by_cell"] = {str(c): edges3[c] for c in CELLS}
    ka1 = {}
    for split, nm in (("all", "unsplit"), ("dphi", "dphi"), ("sign", "sign"), ("softpt", "softpt")):
        classes = class_masks(split, ev, None, cells_list, edges3)
        sumos = np.zeros_like(osall)
        summ = {l: np.zeros((2, nrow, H.NPT, nf)) for l in lines}
        rows = []
        for label, mos, mss, k in classes:
            osd = dhist(ev["os"], mos, region)
            ssd = dhist(ev["ss"], mss, region)
            sumos += osd
            hov = {}
            for l in lines:
                D = dumps[l]
                if split == "all":
                    mm = np.ones(D["w"].size, bool)
                elif split == "dphi":
                    v = np.arccos(np.clip(D["cosd"], -1, 1))
                    cc = np.array(cells_list)[D["b"].astype(int)]
                    e = np.array([edges3.get(c, (0, 0)) for c in range(20)])
                    mm = (np.where(v < e[cc, 0], 0, np.where(v < e[cc, 1], 1, 2)) == k)
                elif split == "softpt":
                    mm = (np.digitize(np.minimum(D["pp"], D["pn"]), SOFT_EDGES) - 1) == k
                else:
                    mm = (D["sind"] > 0) == (k == 0)
                h = mhist(D, np.where(mm, D["w"], 0.0), nrow, nf, ed)
                hov[l] = h
                summ[l] += h
            B = C.build2(lines, osd, ssd, M, hov=hov, region=region, weight_pt=weight_pt)
            tasks = [("base", label, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]) for c, d in B["cells"].items()]
            cells = {}
            for nm_, c, o in ex.map(C.work, tasks):
                cells[str(c)] = o
            excl = C.excluded(cells)
            dd = C.combine_cells(cells, "delta1e4", "err_delta1e4", exclude=excl)
            ss_ = C.combine_cells(cells, "s", "err_s", exclude=excl)
            rows.append({"label": label, "excluded_cells": excl, "combined_delta1e4": dd, "combined_s": ss_, "n_data_os": float(osd[CELLS].sum()), "cells": cells})
            print("%-6s %-8s %-9s excl %-9s delta %+6.2f +- %.2f   s %.4f +- %.4f   OS pairs %d" % (name, split, label, ",".join(excl) or "-", dd["mean"], dd["err"], ss_["mean"], ss_["err"], osd[CELLS].sum()), flush=True)
        ka1[split] = {"data_os_sum_abs_difference": float(np.abs(sumos - osall).sum()), "data_os_total": float(osall.sum()),
                      "model_largest_relative_difference": {l: float(np.abs(summ[l] - M[l]["h"]["N"]).max() / M[l]["h"]["N"].max()) for l in lines}}
        if len(rows) > 1:
            d = np.array([r["combined_delta1e4"]["mean"] for r in rows])
            e = np.array([r["combined_delta1e4"]["err"] for r in rows])
            m = (d / e ** 2).sum() / (1 / e ** 2).sum()
            chi = float(((d - m) ** 2 / e ** 2).sum())
            res["splits"][split] = {"classes": rows, "spread_chi2": chi, "spread_ndf": len(rows) - 1, "weighted_mean": float(m),
                                    "largest_difference_between_classes": float(d.max() - d.min())}
            print("   %s: chi2 of the class deltas about their mean %.1f/%d, largest difference %.2f" % (split, chi, len(rows) - 1, d.max() - d.min()), flush=True)
        else:
            res["splits"][split] = {"classes": rows}
    r0 = res["splits"]["all"]["classes"][0]
    ka2 = {"delta_diff": r0["combined_delta1e4"]["mean"] - stored["combined_delta1e4"]["mean"], "s_diff": r0["combined_s"]["mean"] - stored["combined_s"]["mean"]}
    ka2["pass"] = bool(abs(ka2["delta_diff"]) < 0.01 and abs(ka2["s_diff"]) < 1e-4)
    ka1["pass"] = bool(all(v["data_os_sum_abs_difference"] < 1e-6 * v["data_os_total"] and all(x < 1e-9 for x in v["model_largest_relative_difference"].values()) for v in ka1.values()))
    res["U6-KA1"], res["U6-KA2"] = ka1, ka2
    print("%s: U6-KA1 %s, U6-KA2 %s (delta diff %.1e)" % (name, "PASS" if ka1["pass"] else "FAIL", "PASS" if ka2["pass"] else "FAIL", ka2["delta_diff"]), flush=True)
    return res


def main():
    t0 = time.time()
    D0 = np.load(os.path.join(H.HERE, "ho_data.npz"))
    Dn = np.load(os.path.join(C.NI_DIR, "ni_data.npz"))
    stored = C.stored_fit()["configurations"]
    out = {"label": "probe; one implementation; sandbox numbers"}
    with ProcessPoolExecutor(NW) as ex:
        evu = ups_events()
        dumps = {l: {k: v for k, v in np.load(os.path.join(C.CACHE_UO, "dump_%s.npz" % l)).items()} for l in C.UPS}
        out["Upsilon"] = run_resonance(ex, "Ups", "Ups", C.UPS, evu, D0["Ups_os"], D0["Ups_ss"], C.load_M(), dumps, True, stored["Ups|weighted"]["variants"]["N"])
        json.dump(out, open(os.path.join(HERE, "uo_u6_results.json"), "w", encoding="utf-8"), indent=1, default=float)
        evc = charm_events()
        dj = {"Jpsi": {k: v for k, v in np.load(os.path.join(C.CACHE_UO, "dump_Jpsi.npz")).items()}}
        out["Jpsi"] = run_resonance(ex, "Jpsi", "Jpsi", ["Jpsi"], evc, Dn["Jpsi_os"], Dn["Jpsi_ss_all"], {"Jpsi": C.load_model("Jpsi")}, dj, False,
                                    stored["Jpsi|rule, SS all"]["variants"]["N"])
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "uo_u6_results.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

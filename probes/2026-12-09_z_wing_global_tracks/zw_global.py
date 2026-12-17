# -*- coding: utf-8 -*-
"""Is the Z's excess at 97-101 GeV made of pairs in which one muon has no global track?  (probe; CPU, no kernel pass)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.

Why.  probes/2026-12-04_remaining_nonclosure found, with the twelve-parameter model at c = s = 0 ("zh"), that the data
exceed the model at 97-101 GeV in cells 4 and 9 (mean |eta| < 1.2, mean pT >= 40 GeV) by 2,057 +- 266 pairs
(rn_z_regions.json), and listed three unexcluded causes without evidence for any.  On 2026-12-08 the selections of
model and data were compared on one more point:
  model  the kernel was learned from full-simulation muons of "caliber B'": DeltaR(reco, gen) < 0.01 AND pass_dxy
         (|Muon_dxy| < 0.05 cm).  In these open-data files Muon_dxy is -999 when the muon has no global track, so
         caliber B' contains only muons WITH a global track (src/otus_fastsim/caliber.py; the dataset's manifest).
  data   exactly two muons of opposite charge, pT > 3.5 GeV, |eta| < 2.4.  No requirement on the kind of muon.
So the data contain pairs with a muon that the kernel's population excludes.  This probe asks how many, what their
mass distribution is, and whether they account for the excess.

Already seen before the predictions below were written (exploratory look, 2026-12-08, the conversation of that day):
the counts of data pairs with and without two global tracks per mass region, and the same in the full simulation.
PG1 and PG2 are therefore informed by those counts: they test the arithmetic through the fit, they are not blind.
PG3 and PG4 had no number behind them.

What is done
  data    D:/otus_program_data/dimuon_dxy_v1/z_B.npz, z_C.npz (opposite sign, exactly two muons, 60-120 GeV, with the
          impact parameters; 2026-12-03).  A muon "has a global track" when dxy > -900.  Cell = 5 * (class of the mean
          |eta|) + (class of the mean pT) from the reconstructed muons, 1 GeV bins from 60 to 120, sums of
          (1, x, x^2), x = m - 91.1876, for: all pairs; pairs with two global tracks ("both"); the rest ("not both").
  model   the stored per-bin sums of the model "zh" (rn_z_shape.npz, hist_zh).  Not recomputed.
  fit     rn_z_shape.py's fit, copied: per cell, opposite sign = N * (model share) + (k0 + k1 x) * same sign over the
          60 bins.  Run twice: with all pairs (reproduces the record) and with the pairs that have two global tracks.
          The same-sign template is the layer's cache in both (same-sign pairs carry no global-track flag here; k0
          and k1 are free, so only its SHAPE is assumed unchanged - a limitation, stated in the NOTE).
  read    data minus background over the model per region and per group of cells; the excess in pairs at 97-101;
          the chi2 of the 60 bins; the variance ratio R(w) inside [91 - w, 91 + w).
  also    the share of "not both" per region in data and in the full simulation's reconstructed pairs
          (sim12353_muons_v1, all matched muons, exactly two, opposite sign), and in the Upsilon and J/psi regions.

Known answers (gates)
  KG1  my histogram of ALL pairs equals the layer's cache (os_Z) per cell and bin: counts within 2 pairs in every bin
       (two pairs is what rounding of the mass at a bin edge can move), sums of x and x^2 within 1e-6 relative per cell.
  KG2  my copy of the fit on the cache's own arrays reproduces the stored N, k0, k1 and chi2 of model zh to 1e-9
       relative for the five cells.
  KG3  with all pairs, the excess at 97-101 in cells 4 + 9 comes out as rn_z_regions.json has it (ratio to 1e-6).
Predictions, written before the first run of the fit with two global tracks (2026-12-09; probabilities mine)
  PG1 (0.7)  cells 4 + 9, 97-101 GeV: the excess falls from 2,057 pairs to below 700.
  PG2 (0.65) cells 4 + 9, 81-85 GeV: data over model falls below 0.992 (it was above 1 with all pairs).
  PG3 (0.6)  cell 4: the chi2 of the 60 bins falls by more than 15 (it was 136.9).
  PG4 (0.5)  cell 4: R(10) comes within 0.005 of 1 (it was 1.0127).
usage: python -B zw_global.py -> zw_global.json, zw_global.npz
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
RN = os.path.join(PROBES, "2026-12-04_remaining_nonclosure")
TP = os.path.join(PROBES, "2026-12-04_twelve_parameters_under_the_rule")
DXY = "D:/otus_program_data/dimuon_dxy_v1"
SIM = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1"
MRES, NB, M_MU = 91.1876, 60, 0.1056583745
CELLS = (4, 8, 9, 13, 14, 19)
FIT_CELLS = (4, 8, 9, 13, 14)
REGIONS = ((60, 76), (76, 81), (81, 85), (85, 89), (89, 93), (93, 97), (97, 101), (101, 106), (106, 120))
GROUPS = {"4+9": (4, 9), "8+13": (8, 13), "14": (14,), "five": FIT_CELLS}
CEN = 60.5 + np.arange(NB)
XN = (CEN - MRES) / 30.0                      # the layer's template coordinate, as in rn_z_shape.py


def cell_of(pt1, eta1, pt2, eta2):
    """As rn_z_truth_shape.cell_of (the fit's cells), from reconstructed muons."""
    ie = np.searchsorted(np.array([0.6, 1.2, 1.8, 2.4]), 0.5 * (np.abs(eta1) + np.abs(eta2)), side="right")
    ip = np.searchsorted(np.array([5.0, 8.0, 15.0, 40.0, 200.0]), 0.5 * (pt1 + pt2), side="right")
    ok = (ie < 4) & (ip < 5) & (0.5 * (pt1 + pt2) >= 3.5)
    return np.where(ok, 5 * ie + ip, -1)


def bin_fit(d, ss, f, x):
    """Copied from rn_z_shape.bin_fit: opposite sign = N f + (k0 + k1 x) same sign; weights 1 / (d + k^2 ss)."""
    k = np.ones_like(d)
    for _ in range(4):
        wgt = 1.0 / np.maximum(d + k * k * ss, 1.0)
        A = np.stack([f, ss, x * ss], axis=1)
        p = np.linalg.solve(A.T @ (A * wgt[:, None]), A.T @ (wgt * d))
        k = p[1] + p[2] * x
    pull = (d - A @ p) * np.sqrt(wgt)
    return p, pull


def window_var(n, s1, s2):
    N = n.sum()
    mu = s1.sum() / N
    return N, mu, s2.sum() / N - mu * mu


def sums(m, cell, mask):
    out = np.zeros((len(CELLS), 3, NB))
    ib = np.floor(m - 60.0).astype(np.int64)
    ok = mask & (ib >= 0) & (ib < NB)
    x = m - MRES
    for i, c in enumerate(CELLS):
        k = ok & (cell == c)
        out[i, 0] = np.bincount(ib[k], minlength=NB)
        out[i, 1] = np.bincount(ib[k], weights=x[k], minlength=NB)
        out[i, 2] = np.bincount(ib[k], weights=x[k] * x[k], minlength=NB)
    return out


def load_data(kind):
    d = {}
    for per in "BC":
        with np.load(os.path.join(DXY, "%s_%s.npz" % (kind, per))) as z:
            for k in ("m", "pt1", "eta1", "pt2", "eta2", "dxy1", "dxy2"):
                d.setdefault(k, []).append(z[k])
    d = {k: np.concatenate(v) for k, v in d.items()}
    d["both"] = (d["dxy1"] > -900) & (d["dxy2"] > -900)
    return d


def analyse(osz, ssz, hist):
    """The fit and the readings of rn_z_shape.py / rn_z_regions.py for the five cells."""
    rec, per = {}, {}
    for i, c in enumerate(CELLS):
        if c not in FIT_CELLS:
            continue
        h = hist[i]
        f = h[:, 0] / h[:, 0].sum()
        d, d1, d2 = osz[i, 0], osz[i, 1], osz[i, 2]
        s, s1, s2 = ssz[i, 0], ssz[i, 1], ssz[i, 2]
        p, pull = bin_fit(d, s, f, XN)
        k = p[1] + p[2] * XN
        sig, sig1, sig2 = d - k * s, d1 - k * s1, d2 - k * s2
        vard, model = d + k * k * s, p[0] * f
        R = {}
        for w in (3, 6, 10):
            sl = slice(31 - w, 31 + w)
            N, mu, v = window_var(sig[sl], sig1[sl], sig2[sl])
            Nm, mum, vm = window_var(h[sl, 0], h[sl, 1], h[sl, 2])
            nb = np.maximum(d[sl], 1.0)
            xb, x2b = d1[sl] / nb, d2[sl] / nb
            dv = (x2b - 2 * mu * xb + mu * mu - v) / N
            R[str(w)] = [float(v / vm), float(np.sqrt(np.sum(vard[sl] * dv * dv)) / vm)]
        rec[str(c)] = {"N": float(p[0]), "k0": float(p[1]), "k1": float(p[2]), "chi2": float(pull @ pull),
                       "chi2_window_bins": float(pull[21:41] @ pull[21:41]), "R": R}
        per[c] = (sig, model, vard)
    groups = {}
    for g, cs in GROUPS.items():
        row = {}
        for lo, hi in REGIONS:
            kk = (CEN > lo) & (CEN < hi)
            sg = sum(per[c][0][kk].sum() for c in cs)
            md = sum(per[c][1][kk].sum() for c in cs)
            vr = sum(per[c][2][kk].sum() for c in cs)
            row["%d-%d" % (lo, hi)] = {"ratio": float(sg / md), "ratio_err": float(np.sqrt(vr) / md),
                                       "excess_pairs": float(sg - md), "excess_err": float(np.sqrt(vr)), "signal": float(sg)}
        groups[g] = row
    return rec, groups


def shares_by_region(m, both, sel):
    row = {}
    for lo, hi in REGIONS:
        k = sel & (m >= lo) & (m < hi)
        nb, nn = int((k & both).sum()), int((k & ~both).sum())
        row["%d-%d" % (lo, hi)] = {"both": nb, "not_both": nn, "share_not_both": nn / max(1, nb + nn)}
    return row


def fullsim_pairs():
    cols = ("event_index", "muon_index", "nMuon", "reco_pt", "reco_eta", "reco_phi", "reco_charge", "dxy", "dR", "pass_dxy")
    acc = {k: [] for k in cols}
    for p in sorted(glob.glob(os.path.join(SIM, "part-*.npz"))):
        with np.load(p) as z:
            g = (z["reco_pt"] > 3.5) & (np.abs(z["reco_eta"]) < 2.4) & (z["reco_charge"] != 0)
            for k in cols:
                acc[k].append(z[k][g])
    r = {k: np.concatenate(v) for k, v in acc.items()}
    ev = r["event_index"].astype(np.int64)
    order = np.lexsort((r["muon_index"].astype(np.int64), ev))
    ev_s = ev[order]
    first = np.flatnonzero(np.r_[True, ev_s[1:] != ev_s[:-1]])
    count = np.diff(np.r_[first, ev_s.size])
    a, b = order[first[count == 2]], order[first[count == 2] + 1]
    keep = (r["reco_charge"][a].astype(np.int64) * r["reco_charge"][b].astype(np.int64) < 0) & (r["nMuon"][a] == 2)
    a, b = a[keep], b[keep]
    f = lambda k, i: r[k][i].astype(np.float64)
    pt1, e1, p1, pt2, e2, p2 = f("reco_pt", a), f("reco_eta", a), f("reco_phi", a), f("reco_pt", b), f("reco_eta", b), f("reco_phi", b)
    E1 = np.sqrt(pt1 ** 2 * np.cosh(e1) ** 2 + M_MU ** 2)
    E2 = np.sqrt(pt2 ** 2 * np.cosh(e2) ** 2 + M_MU ** 2)
    m = np.sqrt(np.clip(2 * M_MU ** 2 + 2 * (E1 * E2 - pt1 * pt2 * (np.cos(p1 - p2) + np.sinh(e1) * np.sinh(e2))), 0, None))
    has = lambda i: r["dxy"][i] > -900
    inb = lambda i: (r["dR"][i].astype(np.float64) < 0.01) & (r["pass_dxy"][i] == 1)
    return m, cell_of(pt1, e1, pt2, e2), has(a) & has(b), inb(a) & inb(b), {"muons": int(r["reco_pt"].size),
            "muon_share_without_global_track": float(np.mean(r["dxy"] <= -900)), "muon_share_outside_caliber": float(1.0 - np.mean((r["dR"].astype(np.float64) < 0.01) & (r["pass_dxy"] == 1)))}


def main():
    t0 = time.time()
    out = {"label": "probe; the Z's wing excess and the pairs with a muon without a global track", "known_answers": {}, "predictions": {}}
    zs = np.load(os.path.join(RN, "rn_z_shape.npz"))
    hist = zs["hist_zh"]
    rec0 = json.load(open(os.path.join(RN, "rn_z_shape.json"), encoding="utf-8"))["cells"]
    reg0 = json.load(open(os.path.join(RN, "rn_z_regions.json"), encoding="utf-8"))
    cache = np.load(os.path.join(TP, "layer_all_cs0", "cache.npz"))
    osz, ssz = cache["os_Z"], cache["ss_Z"]
    print("cache os_Z", osz.shape, "ss_Z", ssz.shape, "hist_zh", hist.shape, flush=True)

    d = load_data("z")
    cell = cell_of(d["pt1"].astype(np.float64), d["eta1"].astype(np.float64), d["pt2"].astype(np.float64), d["eta2"].astype(np.float64))
    allm = np.ones(d["m"].size, bool)
    h_all, h_both, h_not = sums(d["m"], cell, allm), sums(d["m"], cell, d["both"]), sums(d["m"], cell, ~d["both"])

    # KG1
    nc = min(osz.shape[0], len(CELLS))
    dn = float(np.abs(h_all[:nc, 0] - osz[:nc, 0]).max())
    rel = max(float(abs(h_all[i, j].sum() / osz[i, j].sum() - 1.0)) for i in range(nc) for j in (1, 2))
    kg1 = bool(dn <= 2.0 and rel < 1e-6)
    out["known_answers"]["KG1"] = {"largest_count_difference_in_a_bin": dn, "largest_relative_difference_of_the_sums_of_x_and_x2": rel,
                                   "pairs_mine": float(h_all[:nc, 0].sum()), "pairs_cache": float(osz[:nc, 0].sum()), "pass": kg1}
    print("KG1 largest count difference %.1f, sums relative %.2e -> %s" % (dn, rel, "pass" if kg1 else "FAIL"), flush=True)

    # KG2, KG3 on the cache's own arrays
    rec_c, grp_c = analyse(osz, ssz, hist)
    worst = 0.0
    for c in FIT_CELLS:
        for k in ("N", "k0", "k1", "chi2"):
            worst = max(worst, abs(rec_c[str(c)][k] / rec0[str(c)]["zh"][k] - 1.0))
    kg2 = bool(worst < 1e-9)
    out["known_answers"]["KG2"] = {"largest_relative_difference": worst, "pass": kg2}
    print("KG2 largest relative difference to the stored fit %.2e -> %s" % (worst, "pass" if kg2 else "FAIL"), flush=True)
    stored = None
    try:
        zz = reg0["models"]["zh"]
        for key in ("groups", "sums", "group"):
            if key in zz and "4+9" in zz[key]:
                stored = zz[key]["4+9"]["97-101"]
        if stored is None and "4+9" in zz:
            stored = zz["4+9"]["97-101"]
    except Exception as e:                                             # the record's layout is read, not assumed
        print("KG3: could not read the stored group:", type(e).__name__, e)
    mine = grp_c["4+9"]["97-101"]
    if stored is not None:
        st_ratio = float(stored[0]) if isinstance(stored, (list, tuple)) else float(stored.get("ratio"))
        kg3 = bool(abs(mine["ratio"] / st_ratio - 1.0) < 1e-6)
        out["known_answers"]["KG3"] = {"mine_ratio": mine["ratio"], "stored_ratio": st_ratio, "mine_excess_pairs": mine["excess_pairs"],
                                       "mine_excess_err": mine["excess_err"], "pass": kg3}
    else:
        kg3 = bool(abs(mine["excess_pairs"] - 2057.0) < 1.0 and abs(mine["excess_err"] - 266.0) < 1.0)
        out["known_answers"]["KG3"] = {"mine_excess_pairs": mine["excess_pairs"], "mine_excess_err": mine["excess_err"],
                                       "stored": "2,057 +- 266 (decision record, 2026-12-04); the json's group was not found", "pass": kg3}
    print("KG3 excess at 97-101 in cells 4+9 with all pairs: %.0f +- %.0f -> %s" % (mine["excess_pairs"], mine["excess_err"], "pass" if kg3 else "FAIL"), flush=True)
    if not (kg1 and kg2 and kg3):
        out["stopped"] = "a known answer failed; nothing below was run"
        json.dump(out, open(os.path.join(HERE, "zw_global.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")

    rec_a, grp_a = analyse(h_all, ssz, hist)
    rec_b, grp_b = analyse(h_both, ssz, hist)
    out["fit_all_pairs"] = {"cells": rec_a, "groups": grp_a}
    out["fit_two_global_tracks"] = {"cells": rec_b, "groups": grp_b}

    e_b = grp_b["4+9"]["97-101"]
    out["predictions"]["PG1"] = {"excess_all": grp_a["4+9"]["97-101"]["excess_pairs"], "excess_two_global": e_b["excess_pairs"], "err": e_b["excess_err"],
                                 "hit": bool(e_b["excess_pairs"] < 700.0)}
    r_lo = grp_b["4+9"]["81-85"]
    out["predictions"]["PG2"] = {"ratio_all": grp_a["4+9"]["81-85"]["ratio"], "ratio_two_global": r_lo["ratio"], "err": r_lo["ratio_err"], "hit": bool(r_lo["ratio"] < 0.992)}
    out["predictions"]["PG3"] = {"chi2_all": rec_a["4"]["chi2"], "chi2_two_global": rec_b["4"]["chi2"], "hit": bool(rec_a["4"]["chi2"] - rec_b["4"]["chi2"] > 15.0)}
    out["predictions"]["PG4"] = {"R10_all": rec_a["4"]["R"]["10"], "R10_two_global": rec_b["4"]["R"]["10"], "hit": bool(abs(rec_b["4"]["R"]["10"][0] - 1.0) < 0.005)}

    # the class "not both": shares per region, data and full simulation
    c49 = np.isin(cell, (4, 9))
    out["shares_data"] = {"all_cells": shares_by_region(d["m"], d["both"], allm), "cells_4_9": shares_by_region(d["m"], d["both"], c49),
                          "pairs": int(d["m"].size), "share_both": float(d["both"].mean())}
    ms, cs, bs, cal, info = fullsim_pairs()
    s60 = (ms >= 60) & (ms < 120)
    out["shares_fullsim"] = {"all_cells": shares_by_region(ms, bs, s60), "cells_4_9": shares_by_region(ms, bs, s60 & np.isin(cs, (4, 9))),
                             "cells_4_9_outside_caliber": shares_by_region(ms, cal, s60 & np.isin(cs, (4, 9))),
                             "pairs_60_120": int(s60.sum()), "share_both": float(bs[s60].mean()), "share_both_in_caliber": float(cal[s60].mean()), **info}
    # the other resonances, for information
    other = {}
    for kind, wins in (("upsilon", {"Y1S window 9.2103-9.7103": (9.2103, 9.7103), "below 8.6-9.1": (8.6, 9.1), "above 10.6-11.4": (10.6, 11.4)}),
                       ("charm", {"J/psi window 2.95-3.25": (2.95, 3.25), "psi2S window 3.5661-3.8061": (3.5661, 3.8061), "between 3.30-3.50": (3.30, 3.50)})):
        dd = load_data(kind)
        other[kind] = {"pairs": int(dd["m"].size), "share_both": float(dd["both"].mean())}
        for name, (lo, hi) in wins.items():
            k = (dd["m"] >= lo) & (dd["m"] < hi)
            other[kind][name] = {"pairs": int(k.sum()), "share_not_both": float(1.0 - dd["both"][k].mean())}
    out["shares_other_resonances"] = other
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "zw_global.json"), "w", encoding="utf-8"), indent=1)
    np.savez_compressed(os.path.join(HERE, "zw_global.npz"), centres=CEN, cells=np.array(CELLS), h_all=h_all, h_both=h_both, h_not=h_not,
                        ss=ssz[:len(CELLS)], hist_zh=hist)
    for g in ("4+9", "8+13", "14", "five"):
        print(g, "data over model, all pairs | two global tracks")
        for r in ("76-81", "81-85", "85-89", "89-93", "93-97", "97-101", "101-106"):
            a, b = grp_a[g][r], grp_b[g][r]
            print("   %-8s %.4f +- %.4f (%+7.0f pairs) | %.4f +- %.4f (%+7.0f +- %.0f pairs)" % (r, a["ratio"], a["ratio_err"], a["excess_pairs"], b["ratio"], b["ratio_err"], b["excess_pairs"], b["excess_err"]))
    for c in FIT_CELLS:
        print("cell %2d chi2 %.1f -> %.1f ; window bins %.1f -> %.1f ; R(3) %.4f -> %.4f ; R(10) %.4f -> %.4f ; k0 %.3f -> %.3f" % (
            c, rec_a[str(c)]["chi2"], rec_b[str(c)]["chi2"], rec_a[str(c)]["chi2_window_bins"], rec_b[str(c)]["chi2_window_bins"],
            rec_a[str(c)]["R"]["3"][0], rec_b[str(c)]["R"]["3"][0], rec_a[str(c)]["R"]["10"][0], rec_b[str(c)]["R"]["10"][0], rec_a[str(c)]["k0"], rec_b[str(c)]["k0"]))
    for k, v in out["predictions"].items():
        print(k, "hit" if v["hit"] else "MISS", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != "hit"})
    print("other resonances:", json.dumps(other)[:600])
    print("wall %.0f s" % out["wall_s"])


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): what the background under the Z peak is made of, read from the muons'
isolation, and whether same-sign pairs can stand for its kinematics.

Why: the Z weight takes the data's signal as  opposite-sign pairs - k x same-sign pairs  of the window, k = 1.4 to
2.4 per cell.  z_background_stand_in_check.py: switching that subtraction off moves a and eps by about one
statistical error, so the kinematics assumed for the background matter.  The same-sign pairs are only 1/k of the
background.  Two readings of the excess (k - 1):
  (i)  the same processes as the same-sign pairs (muons from heavy quarks: more opposite-sign than same-sign
       pairs, similar kinematics) -> same-sign pairs are a fair stand-in;
  (ii) other processes with isolated muons (top pairs, two W, tau pairs) -> they are not in the same-sign
       pairs and need not be spread like them.
The pair files carry no isolation.  The open-data files with run numbers (records 12365, 12366) do:
Muon_pfRelIso03_all, the sum of the particles' pT in a cone of 0.3 around the muon over the muon's pT.  A muon
from a Z, a W or a top is isolated (small value); a muon inside a jet is not.

Per pair I_min, I_max = the smaller and the larger of the two muons' isolation.  For a threshold t, three classes:
   class 2: both muons not isolated (I_min > t);  class 1: exactly one;  class 0: both isolated (I_max <= t).
Per cell and class c in (1, 2), on the mass 60 to 120 GeV in 1 GeV bins (all 60 bins):
   opposite-sign_c(m) = alpha_c x opposite-sign_0(m) + k_c x same-sign_c(m)            (weighted least squares)
alpha_c x class 0 is the Z that fails the isolation; k_c x same-sign_c is the background of that class.
Background of the window in classes 1 and 2: b_c = k_c x same-sign_c(window).  Class 0 cannot be fitted this way
(it IS the signal); its background is what the template says is left:  b_0 = B - b_1 - b_2, with
B = k_template x all same-sign pairs of the window.  If the excess were all of kind (i), b_0 would be about
k_2 x same-sign_0; what is above that is of kind (ii).
Kinematics (window, six cells added): class 2 and class 1, opposite-sign minus alpha x class 0 against
k x same-sign, in the pair pT, the two muon pT and |y|.

Thresholds: 0.1, 0.2, 0.5, 1.0 (no value has a reason of its own; a conclusion counts only if all four give it).
Nothing here uses the charge of a particular muon (only whether the two are equal).

Known answer: the opposite-sign pairs of the window per cell must be those of the pair files
(ss_template.json: 773743, 1184022, 872787, 766365, 732177, 328245) if these files are the same events.

Written before looking (2026-11-29, 00:20):
 I1  more than 80% of the same-sign pairs of the window (six cells added) have at least one muon with isolation
     above 0.2.  Probability 0.6.
 I2  k_2 (t = 0.2), six cells added, lies between 1.2 and 2.0.  Probability 0.5.
 I3  the part of kind (ii) is less than 30% of the window's background (six cells added) at every threshold.
     Probability 0.5.
 I4  class 2, t = 0.2: chi2 / bins below 2 for the pair pT and for the softer muon's pT.  Probability 0.4.

usage: python -B z_background_isolation.py read | look
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
CACHE = "D:/otus_program_data/z_background_isolation"
FILES = ("D:/cms_opendata/12365/Run2012B_DoubleMuParked.root", "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root")
MMU = 0.1056583745
CELLS = (4, 8, 9, 13, 14, 19)
K_TEMPLATE = (1.380851, 1.689555, 1.469048, 1.561773, 1.457578, 2.447152)
OS_WINDOW = (773743, 1184022, 872787, 766365, 732177, 328245)
THRESHOLDS = (0.1, 0.2, 0.5, 1.0)
EDGES_M = np.arange(60.0, 120.01, 1.0)
VARS = {"pair pT": ("pt", np.array([0, 5, 10, 15, 20, 30, 40, 60, 100, 200.0])), "softer muon pT": ("lo", np.array([3.5, 10, 15, 20, 25, 30, 35, 40, 50, 80.0])),
        "harder muon pT": ("hi", np.array([10, 20, 25, 30, 35, 40, 45, 50, 60, 80, 150.0])), "|y|": ("absy", np.arange(0.0, 2.41, 0.3))}


def read():
    import awkward as ak
    import uproot
    os.makedirs(CACHE, exist_ok=True)
    keys = ("m", "pt", "absy", "pt1", "eta1", "pt2", "eta2", "iso1", "iso2", "same")
    out = {k: [] for k in keys}
    n_events = 0
    for path in FILES:
        with uproot.open(path) as f:
            for a in f["Events"].iterate(["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_pfRelIso03_all"], step_size="300 MB"):
                n_events += len(a)
                a = a[a["nMuon"] == 2]
                pt, eta, phi, ch, iso = (ak.to_numpy(a[k]).astype(np.float64) for k in ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_pfRelIso03_all"))
                p = pt * np.cosh(eta)
                e = np.sqrt(p * p + MMU * MMU)
                px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
                E, PX, PY, PZ = e.sum(1), px.sum(1), py.sum(1), pz.sum(1)
                m = np.sqrt(np.clip(E * E - PX * PX - PY * PY - PZ * PZ, 0, None))
                ok = (m >= 60.0) & (m < 120.0) & (pt.min(1) > 3.5) & (np.abs(eta).max(1) < 2.4)
                y = 0.5 * np.log((E + PZ) / (E - PZ))
                for k, v in (("m", m), ("pt", np.hypot(PX, PY)), ("absy", np.abs(y)), ("pt1", pt[:, 0]), ("eta1", eta[:, 0]), ("pt2", pt[:, 1]), ("eta2", eta[:, 1]),
                             ("iso1", iso[:, 0]), ("iso2", iso[:, 1]), ("same", (ch[:, 0] * ch[:, 1] > 0).astype(np.float64))):
                    out[k].append(v[ok].astype(np.float32 if k != "m" else np.float64))
        print(path, "events so far", n_events, flush=True)
    out = {k: np.concatenate(v) for k, v in out.items()}
    np.savez(os.path.join(CACHE, "pairs_60_120.npz"), n_events=n_events, **out)
    print("pairs 60 to 120 GeV, two muons: %d (same-sign %d)" % (out["m"].size, int(out["same"].sum())))


def fit2(y, a, b):
    """y = alpha a + k b, weights 1 / max(y + ..., 1); returns alpha, k, error of k, chi2, bins."""
    use = (a + b + y) > 0
    w = 1.0 / np.clip(y[use], 1.0, None)
    X = np.stack([a[use], b[use]], axis=1)
    for _ in range(3):
        N = X.T @ (X * w[:, None])
        p = np.linalg.solve(N, X.T @ (w * y[use]))
        w = 1.0 / np.clip(X @ p + p[0] ** 2 * a[use] + p[1] ** 2 * b[use], 1.0, None)
    cov = np.linalg.inv(N)
    return float(p[0]), float(p[1]), float(np.sqrt(cov[1, 1])), float(np.sum(w * (y[use] - X @ p) ** 2)), int(use.sum())


def look():
    from otus_fastsim.anchors import cells as grid
    with np.load(os.path.join(CACHE, "pairs_60_120.npz")) as z:
        D = {k: z[k] for k in z.files if k != "n_events"}
    cell = np.asarray(grid.assign(D["pt1"].astype(np.float64), D["eta1"].astype(np.float64), D["pt2"].astype(np.float64), D["eta2"].astype(np.float64))["cell"])
    D["lo"], D["hi"] = np.minimum(D["pt1"], D["pt2"]), np.maximum(D["pt1"], D["pt2"])
    imin, imax = np.minimum(D["iso1"], D["iso2"]), np.maximum(D["iso1"], D["iso2"])
    same = D["same"] > 0
    win = (D["m"] >= 81.0) & (D["m"] < 101.0)
    wb = (EDGES_M[:-1] >= 81.0) & (EDGES_M[:-1] < 101.0)
    res = {"known_answer": {}, "thresholds": {}}
    print("=== known answer: opposite-sign pairs of the window per cell, here and in the pair files ===")
    for c, n_ref in zip(CELLS, OS_WINDOW):
        n = int((win & ~same & (cell == c)).sum())
        res["known_answer"][str(c)] = [n, n_ref]
        print(" cell %2d: %8d  %8d  %+d" % (c, n, n_ref, n - n_ref))
    in6 = np.isin(cell, CELLS)
    nss = float((win & same & in6).sum())
    print("\nsame-sign pairs of the window, six cells: %d ; share with at least one muon above t: " % nss + " ; ".join(
        "%g: %.3f" % (t, (win & same & in6 & (imax > t)).sum() / nss) for t in THRESHOLDS) + " ; both above t: " + " ; ".join(
        "%g: %.3f" % (t, (win & same & in6 & (imin > t)).sum() / nss) for t in THRESHOLDS))
    res["same_sign_window"] = {"pairs": nss, "share_at_least_one_above": {str(t): float((win & same & in6 & (imax > t)).sum() / nss) for t in THRESHOLDS},
                               "share_both_above": {str(t): float((win & same & in6 & (imin > t)).sum() / nss) for t in THRESHOLDS}}
    hm = lambda k: np.histogram(D["m"][k], bins=EDGES_M)[0].astype(np.float64)
    for t in THRESHOLDS:
        cls = np.where(imin > t, 2, np.where(imax > t, 1, 0))
        R = {"cells": {}}
        tot = {"B": 0.0, "b1": 0.0, "b2": 0.0, "qcd_like_0": 0.0, "ss": [0.0, 0.0, 0.0], "z_fail": [0.0, 0.0]}
        kin = {name: {c: {"os": 0.0, "pred": 0.0, "var": 0.0} for c in (1, 2)} for name in VARS}
        print("\n=== t = %g ===\ncell | same-sign of the window: class 0, 1, 2 | k_1 +- | k_2 +- | chi2/bins 1, 2 | Z failing: class 1, 2 | B (template) | b_1 | b_2 | b_0 = rest | k_2 x same-sign_0" % t)
        for c, kt in zip(CELLS, K_TEMPLATE):
            kc = cell == c
            ssw = [float((win & same & kc & (cls == j)).sum()) for j in (0, 1, 2)]
            os0 = hm(kc & ~same & (cls == 0))
            B = kt * sum(ssw)
            row = {"same_sign_window_by_class": ssw, "B_template": B}
            b = {}
            for j in (1, 2):
                al, k, ek, chi, nb = fit2(hm(kc & ~same & (cls == j)), os0, hm(kc & same & (cls == j)))
                b[j] = k * ssw[j]
                row["class_%d" % j] = {"alpha": al, "k": k, "k_error": ek, "chi2": chi, "bins": nb, "Z_failing_in_window": al * os0[wb].sum(), "background_of_window": b[j]}
                for name, (key, edges) in VARS.items():
                    h = lambda sel: np.histogram(D[key][win & kc & sel], bins=edges)[0].astype(np.float64)
                    o, s, z0 = h(~same & (cls == j)), h(same & (cls == j)), h(~same & (cls == 0))
                    kin[name][j]["os"] = kin[name][j]["os"] + o - al * z0
                    kin[name][j]["pred"] = kin[name][j]["pred"] + k * s
                    kin[name][j]["var"] = kin[name][j]["var"] + o + al * al * z0 + k * k * s
            b0, q0 = B - b[1] - b[2], row["class_2"]["k"] * ssw[0]
            row.update({"b_0_rest": b0, "k_2_times_same_sign_0": q0})
            R["cells"][str(c)] = row
            tot["B"] += B
            tot["b1"] += b[1]
            tot["b2"] += b[2]
            tot["qcd_like_0"] += q0
            for j in range(3):
                tot["ss"][j] += ssw[j]
            print(" %3d | %7.0f %7.0f %7.0f | %.3f %.3f | %.3f %.3f | %.0f/%d %.0f/%d | %7.0f %6.0f | %7.0f | %7.0f | %7.0f | %7.0f | %7.0f" % (
                c, *ssw, row["class_1"]["k"], row["class_1"]["k_error"], row["class_2"]["k"], row["class_2"]["k_error"], row["class_1"]["chi2"], row["class_1"]["bins"],
                row["class_2"]["chi2"], row["class_2"]["bins"], row["class_1"]["Z_failing_in_window"], row["class_2"]["Z_failing_in_window"], B, b[1], b[2], b0, q0))
        b0 = tot["B"] - tot["b1"] - tot["b2"]
        R["six_cells"] = {"B_template": tot["B"], "b_1": tot["b1"], "b_2": tot["b2"], "b_0_rest": b0, "k_2_times_same_sign_0": tot["qcd_like_0"],
                          "k_2_overall": tot["b2"] / tot["ss"][2], "k_1_overall": tot["b1"] / tot["ss"][1],
                          "share_of_kind_ii": (b0 - tot["qcd_like_0"]) / tot["B"], "share_class_0_of_B": b0 / tot["B"]}
        print(" six cells: B %.0f = class 2: %.0f (%.1f%%) + class 1: %.0f (%.1f%%) + class 0 (rest): %.0f (%.1f%%) ; k_2 %.3f, k_1 %.3f ; of class 0, like the same-sign pairs (k_2 x same-sign_0): %.0f ; kind (ii): %.1f%% of B" % (
            tot["B"], tot["b2"], 100 * tot["b2"] / tot["B"], tot["b1"], 100 * tot["b1"] / tot["B"], b0, 100 * b0 / tot["B"], R["six_cells"]["k_2_overall"], R["six_cells"]["k_1_overall"],
            tot["qcd_like_0"], 100 * R["six_cells"]["share_of_kind_ii"]))
        R["kinematics"] = {}
        for name in VARS:
            for j in (2, 1):
                o, p_, v = kin[name][j]["os"], kin[name][j]["pred"], kin[name][j]["var"]
                use = v > 20
                chi = float(np.sum((o - p_)[use] ** 2 / v[use]))
                e = VARS[name][1]
                cen = 0.5 * (e[1:] + e[:-1])
                mo, mp = float(np.sum(o * cen) / o.sum()), float(np.sum(p_ * cen) / p_.sum())
                R["kinematics"]["%s | class %d" % (name, j)] = {"chi2": chi, "bins": int(use.sum()), "mean_opposite_sign_background": mo, "mean_k_same_sign": mp, "ratio_per_bin": (o / np.where(p_ > 0, p_, np.nan)).tolist(),
                                                                "ratio_error_per_bin": (np.sqrt(v) / np.where(p_ > 0, p_, np.nan)).tolist(), "edges": e.tolist()}
                print("   %-15s class %d: chi2 %7.1f / %d bins ; mean (bin centres): opposite-sign background %.2f, k x same-sign %.2f ; ratio per bin: %s" % (
                    name, j, chi, use.sum(), mo, mp, " ".join("%.2f" % x for x in o / np.where(p_ > 0, p_, np.nan))))
        res["thresholds"][str(t)] = R
    with open(os.path.join(HERE, "z_background_isolation.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"read": read, "look": look}[sys.argv[1]]()

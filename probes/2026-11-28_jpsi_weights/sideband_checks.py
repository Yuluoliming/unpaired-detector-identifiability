# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the two weak points of taking the kinematics of the J/psi
background from the sidebands, measured.

Ziqing, 2026-11-28: "use the sidebands; but measure" (1) the signal that leaks into the sidebands and is not
subtracted, (2) that the sidebands are at another mass than the window: if the background's pT spectrum changes
with the mass, they do not quite stand for the window.

Regions: window 2.95-3.25, low sideband 2.70-2.90, high sideband 3.30-3.50.  The window's centre (3.10) is midway
between the sidebands' centres (2.80, 3.40).

(1) THE LEAK.  The signal of each sideband, per cell, from the background probe (n_s x the model's signal share
    of the sideband's bins; kernel-level shape).  Correction: the sidebands' factor is raised so that the
    BACKGROUND part of the sidebands gives the window's background, and the leaked signal is put back with the
    model's own kinematics (model rows whose mass after radiation lies in that sideband, with the weights of the
    main fourth version):
        data signal = window - a x (sidebands - leak),   a = B / (N_sidebands - N_leak)   per cell.
(2) THE MASS.  If the background's kinematics change with the mass, the low and the high sideband differ, and the
    window lies between them.  Variants of the shape: low sideband only; high only; half of the background from
    each (a straight-line interpolation to the window's centre); the main one pools the two, which is 68 to 79%
    low sideband.  And a test that needs no model: the SAME-SIGN pairs have no J/psi, so their window can be
    compared with what their own sidebands predict (pooled, half and half, low only, high only).
All variants go through the chain of the fourth version and the kernel; reading: mean mass and variance per cell
against the main one, in the data's statistical errors (line 0.32).

Written before looking (2026-11-28, 20:10):
 S1  putting the leak back moves no cell by more than 0.32.  Probability 0.6.
 S2  low-only against high-only differ by more than 0.32 in at least one cell.  Probability 0.7.
 S3  half-and-half against the main (pooled) one moves no cell by more than 0.32.  Probability 0.6.
 S4  same-sign pairs: half-and-half predicts the window's pair pT better (smaller chi2) than pooled in both
     groups of cells.  Probability 0.5.

usage: python -B sideband_checks.py     (GPU)
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpsi_weights_v4 as V4  # noqa: E402

W1, W2, V3, GG, P1, CELLS, LINE, Y7, J_CELLS = V4.W1, V4.W2, V4.V3, V4.GG, V4.P1, V4.CELLS, V4.LINE, V4.Y7, V4.J_CELLS
ROOT = os.path.dirname(os.path.dirname(HERE))
KEYS = ("mu_lo", "mu_hi", "pt", "absy", "dphi", "abs_eta_hi", "cell")
LOW, HIGH = (2.70, 2.90), (3.30, 3.50)


def load_regions(folder):
    """Pairs of a data set, two muons, the twelve cells: region 0 window, -1 low sideband, +1 high sideband
    (the half-MeV mass bins of P2.load_data)."""
    DK = P1.DK
    i = lambda a: int(round((a - DK.JLO) / DK.JW))
    out = {}
    for p in sorted(glob.glob(os.path.join(os.path.dirname(DK.PAIRS), folder, "part-*.npz"))):
        with np.load(p) as d:
            bj = np.floor((np.asarray(d["m"], dtype=np.float64) - DK.JLO) / DK.JW).astype(np.int64)
            reg = np.full(bj.size, 9)
            reg[(bj >= i(2.95)) & (bj < i(3.25))] = 0
            reg[(bj >= i(LOW[0])) & (bj < i(LOW[1]))] = -1
            reg[(bj >= i(HIGH[0])) & (bj < i(HIGH[1]))] = 1
            pre = (reg != 9) & (np.asarray(d["nMuon"]) == 2)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
            reg = reg[pre]
        dv = P1.derived(v)
        ok = np.isin(dv["cell"], P1.ONIA)
        for k, x in dv.items():
            out.setdefault(k, []).append(x[ok])
        out.setdefault("region", []).append(reg[ok])
    return {k: np.concatenate(x) for k, x in out.items()}


def leak_counts():
    r = np.load(os.path.join(ROOT, "probes", "2026-11-28_weights_and_background_review_kits", "reference_bkg.npz"))
    s = np.load("D:/otus_program_data/weights_background_review_kit/bkg/signal_shapes.npz")
    e = s["J_edges"]
    c = 0.5 * (e[1:] + e[:-1])
    f = s["J_hist"] / s["J_hist"].sum(axis=1, keepdims=True)
    lo, hi = (c > LOW[0]) & (c < LOW[1]), (c > HIGH[0]) & (c < HIGH[1])
    out = {}
    for i, cell in enumerate(s["J_cells"]):
        out[int(cell)] = {"low": float(r["J_linear_n_s"][i] * f[i][lo].sum()), "high": float(r["J_linear_n_s"][i] * f[i][hi].sum()), "B": float(r["J_linear_bkg_count"][i])}
    return out


def same_sign_closure(SS, res):
    ab = W1.above(SS)
    var = {"pair pT": ("pt", {"low": np.arange(20.0, 30.01, 1.0), "high": np.array([29, 31, 33, 35, 37, 40, 43, 46, 50, 55, 60, 70, 80.0])}),
           "softer muon pT": ("mu_lo", {"low": np.arange(8.0, 15.01, 0.5), "high": np.array([8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 25, 30, 40.0])}),
           "|y|": ("absy", {"low": np.arange(0.0, 2.41, 0.2), "high": np.arange(0.0, 2.41, 0.2)}),
           "opening angle": ("dphi", {"low": np.arange(0.0, 0.31, 0.03), "high": np.arange(0.0, 0.31, 0.03)})}
    print("\n=== same-sign pairs (no J/psi): the window against what the sidebands predict ; chi2 / bins ===")
    print("group of cells | quantity | pooled | half and half | low only | high only | mean: window, low, high")
    res["same_sign_closure"] = {}
    for g, cells in (("low", (2, 7, 12, 17)), ("high", (3, 8, 13, 18))):
        k = ab & np.isin(SS["cell"], cells)
        for name, (key, edges) in var.items():
            h = {r: np.histogram(SS[key][k & (SS["region"] == r)], bins=edges[g])[0].astype(np.float64) for r in (0, -1, 1)}
            n = h[0].sum()
            pred = {"pooled": (h[-1] + h[1]) * n / (h[-1] + h[1]).sum(), "half and half": 0.5 * n * (h[-1] / h[-1].sum() + h[1] / h[1].sum()),
                    "low only": h[-1] * n / h[-1].sum(), "high only": h[1] * n / h[1].sum()}
            vpred = {"pooled": (h[-1] + h[1]) * (n / (h[-1] + h[1]).sum()) ** 2, "half and half": (0.5 * n) ** 2 * (h[-1] / h[-1].sum() ** 2 + h[1] / h[1].sum() ** 2),
                     "low only": h[-1] * (n / h[-1].sum()) ** 2, "high only": h[1] * (n / h[1].sum()) ** 2}
            use = h[0] > 20
            chi = {p: float(np.sum((h[0] - pred[p])[use] ** 2 / (h[0] + vpred[p])[use])) for p in pred}
            means = [float(SS[key][k & (SS["region"] == r)].mean()) for r in (0, -1, 1)]
            res["same_sign_closure"]["%s | %s" % (g, name)] = {"chi2": chi, "bins": int(use.sum()), "mean_window_low_high": means, "pairs_window_low_high": [int(h[r].sum()) for r in (0, -1, 1)]}
            print(" %-5s | %-15s | %6.1f | %6.1f | %6.1f | %6.1f | / %d bins | %.4f %.4f %.4f" % (g, name, chi["pooled"], chi["half and half"], chi["low only"], chi["high only"], use.sum(), *means))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    files, M, b, D0, sig = V4.setup()
    del D0
    OS, SS = load_regions("dimuon_pairs_v1"), load_regions("dimuon_pairs_ss_v1")
    res = {"line": LINE}
    same_sign_closure(SS, res)

    leak = leak_counts()
    ab = W1.above(OS)
    n = {c: {r: float((ab & (OS["cell"] == c) & (OS["region"] == r)).sum()) for r in (0, -1, 1)} for c in J_CELLS}
    print("\ncell | window | low sideband: pairs, leaked signal | high sideband: pairs, leaked signal | background of the window (template) | share of the pooled sidebands that is low")
    res["cells_counts"] = {}
    for c in J_CELLS:
        res["cells_counts"][str(c)] = {"window": n[c][0], "low": n[c][-1], "high": n[c][1], "leak_low": leak[c]["low"], "leak_high": leak[c]["high"], "B": leak[c]["B"]}
        print(" %3d | %8.0f | %7.0f %6.0f (%.1f%%) | %7.0f %5.0f (%.1f%%) | %8.0f | %.2f" % (c, n[c][0], n[c][-1], leak[c]["low"], 100 * leak[c]["low"] / n[c][-1],
                                                                                      n[c][1], leak[c]["high"], 100 * leak[c]["high"] / n[c][1], leak[c]["B"], n[c][-1] / (n[c][-1] + n[c][1])))

    def factors(kind):
        """Per cell: the factor of the low and of the high sideband, and whether the leak is put back."""
        a_lo, a_hi = np.full(20, 0.75), np.full(20, 0.75)
        for c in J_CELLS:
            B, nl, nh, ll, lh = leak[c]["B"], n[c][-1], n[c][1], leak[c]["low"], leak[c]["high"]
            if kind == "main":
                a_lo[c] = a_hi[c] = B / (nl + nh)
            elif kind == "leak put back":
                a_lo[c] = a_hi[c] = B / (nl + nh - ll - lh)
            elif kind == "low sideband only":
                a_lo[c], a_hi[c] = B / nl, 0.0
            elif kind == "high sideband only":
                a_lo[c], a_hi[c] = 0.0, B / nh
            elif kind == "half and half":
                a_lo[c], a_hi[c] = 0.5 * B / nl, 0.5 * B / nh
            elif kind == "half and half, leak put back":
                a_lo[c], a_hi[c] = 0.5 * B / (nl - ll), 0.5 * B / (nh - lh)
        return a_lo, a_hi

    def data_of(kind, w_model=None):
        a_lo, a_hi = factors(kind)
        w = np.where(OS["region"] == 0, 1.0, np.where(OS["region"] == -1, -a_lo[OS["cell"]], -a_hi[OS["cell"]]))
        DD = {k: OS[k] for k in KEYS}
        DD["w"] = w
        if "leak" in kind:
            m8 = W1.above(M)
            add = {k: [] for k in KEYS + ("w",)}
            for c in J_CELLS:
                for side, rng, a in (("low", LOW, a_lo[c]), ("high", HIGH, a_hi[c])):
                    k = np.flatnonzero(m8 & (M["cell"] == c) & (M["mass"] >= rng[0]) & (M["mass"] < rng[1]) & (w_model > 0))
                    if k.size == 0 or a == 0.0:
                        continue
                    ww = w_model[k]
                    for key in KEYS:
                        add[key].append(M[key][k].astype(DD[key].dtype))
                    add["w"].append(a * leak[c][side] * ww / ww.sum())
            DD = {k: np.concatenate([DD[k]] + add[k]) for k in DD}
        return DD

    kinds = ("main", "leak put back", "low sideband only", "high sideband only", "half and half", "half and half, leak put back")
    sets, w_main = {}, None
    for kind in kinds:
        DD = data_of(kind, w_main)
        c = V4.chain4(DD, M, b, Y7, True)
        sets[kind] = c["w"]
        if kind == "main":
            w_main = c["w"]
            rec = np.load(os.path.join(HERE, "jpsi_weight_recipe_v4.npz"))
            res["main_against_the_recipe"] = float(np.max(np.abs(c["w"][:V4.N_FIRST] - rec["check_weights_first_rows"])))
            print("\nmain against jpsi_weight_recipe_v4.npz: largest difference of the first rows' weights %.1e" % res["main_against_the_recipe"])
        res[kind] = {"signal": float(DD["w"][W1.above(DD)].sum()), "index_at_30": [float(v) for v in c["r"]["par"][:, 1]], "rounds": c["rounds"], "last_move": c["move"]}
        print("%-30s signal %.0f ; index at 30: %s ; tables: %d rounds, last move %.1e" % (kind, res[kind]["signal"], " ".join("%.2f" % v for v in c["r"]["par"][:, 1]), c["rounds"], c["move"]), flush=True)
    keep = np.flatnonzero(W1.above(M))[:W2.N_USE]
    GG.setup()
    ks = V3.kernel_stats(M, keep, sets, [74210901])
    others = {k: v for k, v in sets.items() if k != "main"}
    res["cells"], res["worst_in_errors"] = V4.table(ks, others, lambda nme: "main", ks["main"], sig, "variant minus main")
    # low against high directly
    d_lh = {}
    for i, c in enumerate(CELLS):
        if ks["main"]["weight"][i] > 0 and sig.get(c, 0) > 100:
            e_mean, e_var = np.sqrt(ks["main"]["var"][i] / sig[c]), np.sqrt((ks["main"]["m4c"][i] - ks["main"]["var"][i] ** 2) / sig[c])
            d_lh[str(c)] = [float((ks["low sideband only"]["mean"][i] - ks["high sideband only"]["mean"][i]) / e_mean), float((ks["low sideband only"]["var"][i] - ks["high sideband only"]["var"][i]) / e_var)]
    res["low_minus_high"] = d_lh
    print(" low sideband only minus high sideband only (mean, variance): " + " ; ".join("%s: %+.2f %+.2f" % (c, *v) for c, v in d_lh.items()))
    res["seconds"] = float(time.time() - t0)
    with open(os.path.join(HERE, "sideband_checks.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

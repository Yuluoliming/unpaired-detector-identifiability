# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the same-sign template for the background, on the Z and on
the J/psi, with a known answer.

Method, per cell:    data(m) = N_s x share(m) + (k0 + k1 x) x SS(m),   x = (m - m0) / (half range),
on the control bins and the window as one number; share = the model's signal share per bin (kernel at theta = 0),
SS = the same-sign pairs of the data in the same cell.  Two levels: k1 = 0, or k1 free.  The background of the
window is the sum of (k0 + k1 x) SS over the window's bins; its mean mass and variance follow from the same bins.

Regions:  Z     60 to 120 GeV, 1 GeV bins; control [60, 76) and [106, 120); window [81, 101).
          J/psi 2.60 to 3.55 GeV, 10 MeV bins; control [2.70, 2.90) and [3.30, 3.50); window [2.95, 3.25);
                pairs above the trigger steps (softer muon >= 8, harder >= 13 GeV), the eight cells that have data.
Signal shares: Z from ZTG1-r (no weights yet); J/psi from JPG2 with the weights of jpsi_weights.py.

Known answer (real same-sign pairs, no made-up shape): the same-sign pairs are split in two halves by row.  Half
A times (1.5 + 0.3 x), plus the model's signal with the data's N_s, plays the data; half B (scaled by 2) is the
template.  The method must give back the background of the window: count, mean mass, variance.

Readings on the data: k from the low side alone and from the high side alone; the background share of the
window at the two levels; for the J/psi also the share from a straight line through the two sidebands (the
method in use) for comparison.

Written before looking (2026-11-28, 06:02):
 T1  known answer, k1 free: the window's background count comes back within 3 of its errors in every cell of
     both resonances (error from the two halves' counts), and its mean mass within 0.3% of the window's width.
     Probability 0.7.
 T2  known answer, k1 = 0 (a model that is too stiff for the made-up tilt): the count is off by more than 3 errors
     in at least half of the J/psi cells.  Probability 0.5.
 T3  J/psi data: k of the low side and of the high side differ by less than 10% in every cell.  Probability 0.6.
 T4  J/psi data: the background share with k1 free is 2 to 7% below the straight-line share, cell by cell (the
     parabola was 4.5% below, all cells together).  Probability 0.5.

usage: python -B ss_template.py     (GPU)
"""
import glob
import json
import os
import sys

import numpy as np
import torch

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"))
import g3fit3_gpu as GG  # noqa: E402
import jpsi_weight as JW  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

SETUP = {
    "Z": {"cells": (4, 8, 9, 13, 14, 19), "edges": np.arange(60.0, 120.01, 1.0), "ctrl": ((60.0, 76.0), (106.0, 120.0)), "win": (81.0, 101.0), "steps": None},
    "J": {"cells": (2, 3, 7, 8, 12, 13, 17, 18), "edges": np.round(np.arange(2.60, 3.5501, 0.01), 2), "ctrl": ((2.70, 2.90), (3.30, 3.50)), "win": (2.95, 3.25),
          "steps": (8.0, 13.0)},
}
ALL_J = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)


def masks(res):
    s = SETUP[res]
    c = 0.5 * (s["edges"][1:] + s["edges"][:-1])
    win = (c > s["win"][0]) & (c < s["win"][1])
    lo, hi = (c > s["ctrl"][0][0]) & (c < s["ctrl"][0][1]), (c > s["ctrl"][1][0]) & (c < s["ctrl"][1][1])
    x = (c - 0.5 * (s["edges"][0] + s["edges"][-1])) / (0.5 * (s["edges"][-1] - s["edges"][0]))
    return c, win, lo, hi, x


def data_hist(res, folder, halves=False):
    s = SETUP[res]
    e = s["edges"]
    h = np.zeros((2, len(s["cells"]), e.size - 1))
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            k = (np.asarray(d["nMuon"]) == 2) & (m >= e[0]) & (m < e[-1])
            v = {x: np.asarray(d[x][k], dtype=np.float64) for x in ("pt1", "eta1", "pt2", "eta2")}
            m = m[k]
        if s["steps"] is not None:
            ok = (np.minimum(v["pt1"], v["pt2"]) >= s["steps"][0]) & (np.maximum(v["pt1"], v["pt2"]) >= s["steps"][1])
            v, m = {x: y[ok] for x, y in v.items()}, m[ok]
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
        half = np.arange(m.size) % 2
        for i, c in enumerate(s["cells"]):
            for a in (0, 1):
                h[a, i] += np.histogram(m[(cell == c) & (half == a)], bins=e)[0]
    return h if halves else h.sum(axis=0)


def model_hist(res, pool, weights, seed):
    s = SETUP[res]
    all_cells = s["cells"] if res == "Z" else ALL_J
    nb, per = s["edges"].size - 1, (48 if res == "Z" else 12)
    P = GG.pool_to_device(pool)
    m = GG.make_model(res, P, np.arange(pool["n"]), seed, n_rep=1, weights=weights)
    par = GG.G.par4(None)
    h = torch.zeros(len(all_cells) * nb, dtype=torch.float64, device=GG.S["dev"])
    e = torch.as_tensor(s["edges"], device=GG.S["dev"])
    with torch.no_grad():
        for ch in m["chunks"]:
            b, mass, _, _ = GG.chunk_entries(res, ch, par)
            ok = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
            row = torch.div(b[ok], per, rounding_mode="floor")
            ib = torch.clamp(torch.searchsorted(e, mass[ok].contiguous(), right=True) - 1, 0, nb - 1)
            w = torch.ones_like(mass[ok]) if ch["w"] is None else ch["w"][ok]
            h.index_add_(0, row * nb + ib, w)
    GG.free(m)
    h = h.reshape(len(all_cells), nb).cpu().numpy()
    return h[[all_cells.index(c) for c in s["cells"]]]


def pools():
    files = sorted(glob.glob("D:/otus_program_data/ZTG1-r/part_*.bin"))[:24]
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 22) for p in files])
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    z = {"n": int(a.shape[0]), "q": cat(6, 10).astype(np.int8), "pt": cat(3, 7).astype(np.float32), "gpt": cat(3, 7).astype(np.float64),
         "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}
    del a
    rec = JW.load_recipe(os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe.npz"))
    with np.load("D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/model_hi_000_100.npz") as zc:
        M = {k: zc[k] for k in zc.files}
    f64 = lambda k: M[k].astype(np.float64)
    w = JW.weight(rec, f64("pt_pre"), f64("absy_pre"), f64("mu_lo"), f64("mu_hi"), f64("absy"))
    keep = np.flatnonzero(w > 0)[:10000000]
    cj = lambda a_, b_: np.concatenate([M[a_][keep], M[b_][keep]])
    j = {"n": int(keep.size), "q": cj("q1", "q2").astype(np.int8), "pt": cj("pt1", "pt2").astype(np.float32), "gpt": cj("pt1", "pt2").astype(np.float64),
         "eta": cj("eta1", "eta2").astype(np.float32), "phi": cj("phi1", "phi2").astype(np.float32)}
    return z, j, w[keep]


def solve(d, f, t, use, win, x, tilt, t_scale=1.0):
    """data = N_s f + (k0 + k1 x) t on the bins `use` and the window as one number; t is the template (its noise
    enters the weights through t_scale: the template's variance is t_scale x t per bin)."""
    cols = [f, t] + ([t * x] if tilt else [])
    A = np.stack(cols, axis=1)
    A2 = np.concatenate([A[use], A[win].sum(axis=0, keepdims=True)])
    y = np.concatenate([d[use], [d[win].sum()]])
    var = np.clip(y, 1.0, None)
    for _ in range(3):
        w = 1.0 / var
        cov = np.linalg.inv(A2.T @ (A2 * w[:, None]))
        coef = cov @ (A2.T @ (w * y))
        k = coef[1] + (coef[2] * x if tilt else 0.0)
        tv = (k * k * t_scale * t)
        var = np.clip(y, 1.0, None) + np.concatenate([tv[use], [tv[win].sum()]])
    res = y - A2 @ coef
    bk = k * t
    return {"n_s": float(coef[0]), "k0": float(coef[1]), "k1": float(coef[2]) if tilt else 0.0, "chi2": float(np.sum(res * res / var)), "ndf": int(y.size - coef.size),
            "bkg_bins": bk, "k0_error": float(np.sqrt(cov[1, 1]))}


def moments(bk, c, win):
    n = bk[win].sum()
    mu = (bk[win] * c[win]).sum() / n
    return float(n), float(mu), float((bk[win] * (c[win] - mu) ** 2).sum() / n)


def run(res, d_os, ss_halves, share, out):
    c, win, lo, hi, x = masks(res)
    use = lo | hi
    ss = ss_halves.sum(axis=0)
    width = SETUP[res]["win"][1] - SETUP[res]["win"][0]
    print("\n================ %s ================" % res)
    print("known answer (half A x (1.5 + 0.3 x) + signal as data, half B x 2 as template): recovered minus true window background")
    print("cell |   true count | k1 free: count diff / error, mean diff / window width | k1 = 0: count diff / error | chi2/ndf (free, fixed)")
    for i, cell in enumerate(SETUP[res]["cells"]):
        f = share[i] / share[i].sum()
        n_s = d_os[i][win].sum() / f[win].sum()
        true_b = (1.5 + 0.3 * x) * ss_halves[0, i]
        pseudo = n_s * f + true_b
        tb = moments(true_b, c, win)
        err = np.sqrt((1.5 ** 2) * ss_halves[0, i][win].sum() + (1.5 ** 2) * ss_halves[1, i][win].sum())   # the two halves' counts
        r1 = solve(pseudo, f, 2.0 * ss_halves[1, i], use, win, x, True, t_scale=2.0)
        r0 = solve(pseudo, f, 2.0 * ss_halves[1, i], use, win, x, False, t_scale=2.0)
        m1, m0 = moments(r1["bkg_bins"], c, win), moments(r0["bkg_bins"], c, win)
        row = {"true_count": tb[0], "tilt_free": {"count_diff_in_errors": (m1[0] - tb[0]) / err, "mean_diff_over_window_width": (m1[1] - tb[1]) / width,
                                                  "variance_ratio": m1[2] / tb[2], "chi2": r1["chi2"], "ndf": r1["ndf"]},
               "tilt_fixed": {"count_diff_in_errors": (m0[0] - tb[0]) / err, "chi2": r0["chi2"], "ndf": r0["ndf"]}}
        out.setdefault("known_answer", {}).setdefault(res, {})[str(cell)] = row
        print("%4d | %12.0f | %+6.2f  %+.5f | %+7.2f | %.0f/%d  %.0f/%d" % (cell, tb[0], row["tilt_free"]["count_diff_in_errors"], row["tilt_free"]["mean_diff_over_window_width"],
                                                                          row["tilt_fixed"]["count_diff_in_errors"], r1["chi2"], r1["ndf"], r0["chi2"], r0["ndf"]))
    print("data")
    print("cell | OS window | SS/OS | k low side, high side (ratio) | background share: k const, k linear" + (", straight line through the sidebands" if res == "J" else "")
          + " | chi2/ndf const, linear | signal share of the control bins")
    for i, cell in enumerate(SETUP[res]["cells"]):
        f = share[i] / share[i].sum()
        d, t = d_os[i], ss[i]
        r0, r1 = solve(d, f, t, use, win, x, False), solve(d, f, t, use, win, x, True)
        kl, kh = solve(d, f, t, lo, win, x, False), solve(d, f, t, hi, win, x, False)
        dw = d[win].sum()
        row = {"OS_window": float(dw), "SS_over_OS": float(t[win].sum() / dw), "k_low_side": kl["k0"], "k_high_side": kh["k0"],
               "k_difference_in_errors": (kh["k0"] - kl["k0"]) / np.hypot(kl["k0_error"], kh["k0_error"]),
               "share_k_const": moments(r0["bkg_bins"], c, win)[0] / dw, "share_k_linear": moments(r1["bkg_bins"], c, win)[0] / dw,
               "chi2_const": [r0["chi2"], r0["ndf"]], "chi2_linear": [r1["chi2"], r1["ndf"]],
               "signal_share_of_control_bins": float(r1["n_s"] * f[use].sum() / d[use].sum())}
        extra = ""
        if res == "J":
            wl, wh = SETUP[res]["ctrl"][0][1] - SETUP[res]["ctrl"][0][0], SETUP[res]["ctrl"][1][1] - SETUP[res]["ctrl"][1][0]
            row["share_straight_line_through_sidebands"] = float(width / (wl + wh) * (d[lo].sum() + d[hi].sum()) / dw)
            extra = "  %.4f" % row["share_straight_line_through_sidebands"]
        out.setdefault("data", {}).setdefault(res, {})[str(cell)] = row
        print("%4d | %9.0f | %.4f | %.3f %.3f (%.3f, %+.1f err) | %.4f  %.4f%s | %.0f/%d  %.0f/%d | %.3f" % (
            cell, dw, row["SS_over_OS"], kl["k0"], kh["k0"], kh["k0"] / kl["k0"], row["k_difference_in_errors"], row["share_k_const"], row["share_k_linear"], extra,
            *row["chi2_const"], *row["chi2_linear"], row["signal_share_of_control_bins"]))


def main():
    GG.setup()
    zpool, jpool, jw = pools()
    out = {}
    run("Z", data_hist("Z", "dimuon_pairs_v1"), data_hist("Z", "dimuon_pairs_ss_v1", halves=True), model_hist("Z", zpool, None, [74190901]), out)
    del zpool
    torch.cuda.empty_cache()
    run("J", data_hist("J", "dimuon_pairs_v1"), data_hist("J", "dimuon_pairs_ss_v1", halves=True), model_hist("J", jpool, jw, [74190902]), out)
    with open(os.path.join(HERE, "ss_template.json"), "w", encoding="utf-8", newline="\n") as fo:
        json.dump(out, fo, indent=1)


if __name__ == "__main__":
    main()

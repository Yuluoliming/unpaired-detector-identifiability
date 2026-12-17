# -*- coding: utf-8 -*-
"""Probe, attempt 4 (sandbox seeds; numbers not to be quoted): the trigger as a table of steps.

Ziqing, 2026-11-28: the table of steps is worth a try; find a good way to plot it.
The HLT menus of Run2012B/C (read on 2026-11-28) list for this dataset double-muon paths with legs (17, 8),
(13, 8) and (22, 8) GeV and prescaled single-muon paths at 17 and 8 GeV.  An "or" of such paths is, in the plane
(softer muon pT, harder muon pT), constant inside rectangles bounded by 8, 13, 17 and 22 GeV.  So the efficiency
is a table: one free level per rectangle ("block"), and a strip of +-0.5 GeV around each threshold with its own
levels, where the online and offline pT differ.  The reference block (softer 8.5-12.5, harder 17.5-21.5) is 1.
The spectrum before radiation is as in attempt 3: the curve above 22 GeV, and below 22 GeV the curve's index at
22 GeV plus a free delta.  Fit: every block level is moved until the model reproduces the data's count in that
block (the Poisson maximum-likelihood condition for a level), and the spectrum is moved on the (pair pT, |y|)
counts.  chi2 is taken on the fine table (softer pT, harder pT, |y|), over the bins outside the strips: it tests
whether the efficiency is flat inside each block.

Known-answer worlds (sample B plays the data, sample A is the model):
 P  an "or" of four paths, so the table is true: (17, 8) at 0.92 (0.99 when both muons pass 17), (13, 8) at 0.80,
    single 17 at 0.30, single 8 at 0.06; with truth a (index keeps falling) and truth c (frozen below 24 GeV).
 Q  as P with truth a, but the single-muon path at 17 turns on slowly: x (1 - 0.4 exp(-(pT - 17) / 8)).

Written before looking (2026-11-28, 01:00):
 B1  world P: delta between -0.9 and -0.4 for truth a and between -0.05 and +0.4 for truth c; chi2/ndf below 6.
 B2  world P: mean mass in the four low-pT cells within 0.03 MeV of "true spectrum + step 4", both truths.
 B3  world Q: chi2/ndf more than twice that of world P, and delta within 0.3 of world P's (noticed, and harmless
     for delta).  My probability 0.7.
 B4  data: chi2/ndf below 10.  Probability 0.5.
 B5  data: delta between -2 and +2 with an error below 0.2.  Probability 0.6.
 B6  data: the two halves give delta within 3 errors of each other.  Probability 0.5.
 B7  data: level of the block (softer 8.5-12.5, harder 13.5-16.5) between 0.80 and 0.90; level of the blocks with
     softer < 7.5 and harder >= 17.5 between 0.02 and 0.20.  Probability 0.8.

usage: python -B step_table.py ka|data <folder with the .bin files>
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spectrum_fit as F  # noqa: E402
import spectrum_fit2 as G  # noqa: E402
import spectrum_fit3 as H  # noqa: E402

P2, q = F.P2, F.q
K, PT_EDGES, XL = H.K, H.PT_EDGES, H.XL
E = np.array([3.5, 5, 6, 7, 7.5, 8, 8.5, 9, 10, 11, 12, 12.5, 13, 13.5, 14, 15, 16, 16.5, 17, 17.5, 18, 19, 20, 21.5, 22, 22.5, 25, 30, 40, np.inf])
NE = len(E) - 1
TB = np.array([7.5, 8.5, 12.5, 13.5, 16.5, 17.5, 21.5, 22.5])
NB = len(TB) + 1
BLK = np.searchsorted(TB, E[:-1], side="right")          # block index 0..8 of every fine bin
STRIP = np.isin(BLK, (1, 3, 5, 7))
BNAME = ("<7.5", "8", "8.5-12.5", "13", "13.5-16.5", "17", "17.5-21.5", "22", ">=22.5")
REF = 2 * NB + 6


def bins(d):
    ilo = np.clip(np.searchsorted(E, d["mu_lo"], side="right") - 1, 0, NE - 1)
    ihi = np.clip(np.searchsorted(E, d["mu_hi"], side="right") - 1, 0, NE - 1)
    ipt = np.searchsorted(PT_EDGES, d["pt"], side="right") - 1
    return ilo, ihi, np.where((ipt < 0) | (ipt >= K), K, ipt)


def aggregate(M, b):
    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25)
    m = {k: x[win] for k, x in M.items()}
    bb = b[win]
    ilo, ihi, ipt = bins(m)
    ipre = np.clip(np.searchsorted(H.PRE_EDGES, m["pt_pre"], side="right") - 1, 0, H.NPRE - 1)
    iy = H.ybin(m["absy_pre"])
    key = (((ipre * 3 + iy) * NE + ilo) * NE + ihi) * (K + 1) + ipt
    uniq, inv = np.unique(key, return_inverse=True)
    n = uniq.size
    B = np.bincount(inv, weights=bb, minlength=n)
    B2 = np.bincount(inv, weights=bb * bb, minlength=n)
    x = np.bincount(inv, weights=bb * np.log(m["pt_pre"] / 30.0), minlength=n) / B
    r = uniq
    ipt_c = r % (K + 1)
    r = r // (K + 1)
    ihi_c = r % NE
    r = r // NE
    ilo_c = r % NE
    r = r // NE
    return {"B": B, "rel2": B2 / B ** 2, "x": x, "iy": r % 3, "ilo": ilo_c, "ihi": ihi_c, "ipt": ipt_c, "blk": BLK[ilo_c] * NB + BLK[ihi_c]}


def data_hists(D, keep=None):
    d = D if keep is None else {k: x[keep] for k, x in D.items()}
    ilo, ihi, ipt = bins(d)
    iy, w = H.ybin(d["absy"]), d["w"]
    ok = ipt < K
    i3 = (iy * NE + ilo) * NE + ihi
    return {"blk": np.bincount(BLK[ilo] * NB + BLK[ihi], weights=w, minlength=NB * NB),
            "pt": np.bincount((iy * K + ipt)[ok], weights=w[ok], minlength=3 * K).reshape(3, K),
            "vpt": np.bincount((iy * K + ipt)[ok], weights=w[ok] ** 2, minlength=3 * K).reshape(3, K),
            "d3": np.bincount(i3, weights=w, minlength=3 * NE * NE), "v3": np.bincount(i3, weights=w * w, minlength=3 * NE * NE)}


def fit(agg, dh, delta=None, start=None, n_iter=4000, tol=1e-6):
    free = (dh["blk"] > 0)
    free[REF] = False
    if start is None:
        lev, par, d = np.ones(NB * NB), np.tile([0.0, 5.0, 1.0], (3, 1)), 0.0
    else:
        lev, par, d = start["lev"].copy(), start["par"].copy(), start["delta"]
    free_delta = delta is None
    if not free_delta:
        d = delta
    xk = np.log(np.sqrt(PT_EDGES[1:] * PT_EDGES[:-1]) / 30.0)
    xm, mn = np.maximum(xk, XL), np.minimum(xk - XL, 0.0)
    ncol = 9 + int(free_delta)
    A = np.zeros((3 * K, ncol))
    for j in range(3):
        A[j * K:(j + 1) * K, 3 * j:3 * j + 3] = np.stack([np.ones(K), -xk, -(0.5 * xm * xm + XL * mn)], axis=1)
    if free_delta:
        A[:, 9] = np.tile(-mn, 3)
    valid = (dh["pt"] > 300.0).ravel()
    A = A[valid]
    wk = dh["pt"].ravel()[valid] ** 2 / dh["vpt"].ravel()[valid]
    okc = agg["ipt"] < K
    ic = (agg["iy"] * K + agg["ipt"])[okc]
    weights = lambda: agg["B"] * np.exp(H.lns(par, d, agg["x"], agg["iy"])) * lev[agg["blk"]]
    change, it = np.inf, 0
    for it in range(1, n_iter + 1):
        u = np.ones(NB * NB)
        u[free] = dh["blk"][free] / np.bincount(agg["blk"], weights=weights(), minlength=NB * NB)[free]
        lev *= u
        mpt = np.bincount(ic, weights=weights()[okc], minlength=3 * K)
        r = np.log(dh["pt"].ravel()[valid] / mpt[valid])
        step = np.linalg.solve(A.T @ (A * wk[:, None]), A.T @ (wk * r))
        par += 0.7 * step[:9].reshape(3, 3)
        if free_delta:
            d += 0.7 * step[9]
        change = max(np.abs(np.log(u)).max(), np.abs(step).max())
        if change < tol:
            break
    W = weights()
    i3 = (agg["iy"] * NE + agg["ilo"]) * NE + agg["ihi"]
    m3 = np.bincount(i3, weights=W, minlength=3 * NE * NE)
    mv3 = np.bincount(i3, weights=W * W * agg["rel2"], minlength=3 * NE * NE)
    ilo3, ihi3 = (np.arange(3 * NE * NE) // NE) % NE, np.arange(3 * NE * NE) % NE
    sel = (dh["d3"] >= 100.0) & ~STRIP[ilo3] & ~STRIP[ihi3]
    pull = np.zeros(3 * NE * NE)
    ok = dh["d3"] >= 100.0
    pull[ok] = (dh["d3"][ok] - m3[ok]) / np.sqrt(dh["v3"][ok] + mv3[ok])
    return {"lev": lev, "par": par, "delta": float(d), "chi2": float(np.sum(pull[sel] ** 2)), "bins": int(sel.sum()),
            "parameters": int((free & ~np.isin(np.arange(NB * NB) // NB, (1, 3, 5, 7)) & ~np.isin(np.arange(NB * NB) % NB, (1, 3, 5, 7))).sum() + ncol),
            "iterations": it, "last_change": float(change), "free": free, "pull3": pull, "m3": m3}


def fit_ls(agg, dh, start=None, fix_delta=None):
    """Attempt 4b, added after the first known answer failed (01:00).  The alternating fit above (4a) landed, in a
    world where the table is TRUE, on a spectrum too hard by 0.5 at 30 GeV with chi2/ndf 14.  It only matched the
    block totals and the (pair pT, |y|) margin; the shape INSIDE each block, which is what separates a level from
    a spectrum, never entered.  Here the chi2 of the fine table is minimised directly over the ten spectrum
    numbers; for each trial spectrum every block level is set to data over model in that block (exact, one step).
    Written before looking, for this estimator:
     C1  world P: index at 30 GeV within 0.1 of the truth (4.47, 4.65, 4.92); level of the block (softer 8.5-12.5,
         harder 13.5-16.5) within 0.02 of the true 0.821; chi2/ndf below 3; delta as in B1.
     C2  world P: mean mass within 0.03 MeV in the low-pT cells and within 0.01 MeV in the other eight.
     C3  world Q: chi2/ndf more than twice world P's; delta within 0.3 of world P's.
     B4 to B7 carry over to the data unchanged.
    """
    from scipy.optimize import least_squares
    blk = agg["blk"]
    i3 = (agg["iy"] * NE + agg["ilo"]) * NE + agg["ihi"]
    ilo3, ihi3 = (np.arange(3 * NE * NE) // NE) % NE, np.arange(3 * NE * NE) % NE
    used = (dh["d3"] >= 100.0) & ~STRIP[ilo3] & ~STRIP[ihi3]
    free = dh["blk"] > 0
    free[REF] = False

    def model(x):
        par = np.asarray(x[:9]).reshape(3, 3)
        d = x[9] if fix_delta is None else fix_delta
        w0 = agg["B"] * np.exp(H.lns(par, d, agg["x"], agg["iy"]))
        m0 = np.bincount(blk, weights=w0, minlength=NB * NB)
        lev = np.ones(NB * NB)
        ok = free & (m0 > 0)
        lev[ok] = dh["blk"][ok] / m0[ok]
        w = w0 * lev[blk]
        return par, d, lev, np.bincount(i3, weights=w, minlength=3 * NE * NE), np.bincount(i3, weights=w * w * agg["rel2"], minlength=3 * NE * NE)

    def resid(x):
        _, _, _, m3, mv3 = model(x)
        return (dh["d3"][used] - m3[used]) / np.sqrt(dh["v3"][used] + mv3[used])

    if start is None:
        x0 = np.array([0.0, 5.0, 1.0] * 3 + ([0.0] if fix_delta is None else []))
        w0 = agg["B"] * np.exp(H.lns(x0[:9].reshape(3, 3), 0.0, agg["x"], agg["iy"]))
        x0[[0, 3, 6]] = np.log(dh["blk"][REF] / w0[blk == REF].sum())
    else:
        x0 = np.concatenate([start["par"].ravel(), [start["delta"]] if fix_delta is None else []])
    sol = least_squares(resid, x0, method="lm", x_scale="jac", xtol=1e-10, ftol=1e-10, max_nfev=4000)
    par, d, lev, m3, mv3 = model(sol.x)
    cov = np.linalg.inv(sol.jac.T @ sol.jac)
    pull = np.zeros(3 * NE * NE)
    ok = dh["d3"] >= 100.0
    pull[ok] = (dh["d3"][ok] - m3[ok]) / np.sqrt(dh["v3"][ok] + mv3[ok])
    nonstrip_block = ~np.isin(np.arange(NB * NB) // NB, (1, 3, 5, 7)) & ~np.isin(np.arange(NB * NB) % NB, (1, 3, 5, 7))
    return {"lev": lev, "par": par, "delta": float(d), "chi2": float(np.sum(sol.fun ** 2)), "bins": int(used.sum()),
            "parameters": int((free & nonstrip_block).sum() + len(sol.x)), "iterations": int(sol.nfev), "last_change": float(sol.optimality),
            "free": free, "pull3": pull, "m3": m3, "delta_error": float(np.sqrt(cov[9, 9])) if fix_delta is None else float("nan"),
            "index30_error": [float(np.sqrt(cov[3 * j + 1, 3 * j + 1])) for j in range(3)]}


def fit_ls_with_error(agg, dh):
    best = fit_ls(agg, dh)
    best["chi2_shifted"] = [fit_ls(agg, dh, start=best, fix_delta=best["delta"] + s)["chi2"] for s in (-0.5, 0.5)]
    return best


def fit_with_error(agg, dh):
    if ESTIMATOR == "ls":
        return fit_ls_with_error(agg, dh)
    best = fit(agg, dh)
    lo = fit(agg, dh, delta=best["delta"] - 0.5, start=best)
    hi = fit(agg, dh, delta=best["delta"] + 0.5, start=best)
    curv = lo["chi2"] + hi["chi2"] - 2.0 * best["chi2"]
    best["delta_error"] = float(0.5 * np.sqrt(2.0 / curv)) if curv > 0 else float("nan")
    best["chi2_shifted"] = [lo["chi2"], hi["chi2"]]
    return best


def describe(name, r, show_table=True):
    ndf = r["bins"] - r["parameters"]
    print(" %s: delta %+.3f +- %.3f ; chi2 %.0f / %d = %.2f (delta -0.5: %.0f, +0.5: %.0f) ; %d iterations, last change %.1e" % (
        name, r["delta"], r["delta_error"], r["chi2"], ndf, r["chi2"] / ndf, r["chi2_shifted"][0], r["chi2_shifted"][1], r["iterations"], r["last_change"]))
    print("    index at 22 GeV: " + " ".join("%.2f" % x for x in r["par"][:, 1] + r["par"][:, 2] * XL) + " ; at 30: " + " ".join(
        "%.2f" % x for x in r["par"][:, 1]) + " ; curvature: " + " ".join("%.2f" % x for x in r["par"][:, 2]))
    table = {}
    if show_table:
        print("    levels (rows: softer muon block; columns: harder muon block " + " | ".join(BNAME) + ")")
    for i in range(NB):
        row = []
        for j in range(NB):
            v = r["lev"][i * NB + j] if (j >= i and r["free"][i * NB + j]) or i * NB + j == REF else np.nan
            row.append(v)
            if not np.isnan(v):
                table["softer %s, harder %s" % (BNAME[i], BNAME[j])] = q(v)
        if show_table:
            print("      %-10s " % BNAME[i] + " ".join("  .   " if np.isnan(v) else "%6.3f" % v for v in row))
    return {"delta": q(r["delta"]), "delta_error": q(r["delta_error"], 3), "chi2": q(r["chi2"], 6), "ndf": ndf, "chi2_at_delta_minus_and_plus_0p5": [q(x, 6) for x in r["chi2_shifted"]],
            "iterations": r["iterations"], "index_at_22": [q(x) for x in r["par"][:, 1] + r["par"][:, 2] * XL], "index_at_30": [q(x) for x in r["par"][:, 1]],
            "curvature": [q(x) for x in r["par"][:, 2]], "levels": table}


def trigger_paths(mu_lo, mu_hi, slow=False):
    t = lambda x, th: 0.5 * (1.0 + np.tanh((x - th) / 0.12))
    a = (0.92 + 0.07 * t(mu_lo, 17.0)) * t(mu_lo, 8.0) * t(mu_hi, 17.0)
    b = 0.80 * t(mu_lo, 8.0) * t(mu_hi, 13.0)
    c = 0.30 * t(mu_hi, 17.0)
    if slow:
        c = c * (1.0 - 0.4 * np.exp(-np.clip(mu_hi - 17.0, 0, None) / 8.0))
    d = 0.06 * t(mu_hi, 8.0)
    return 1.0 - (1.0 - a) * (1.0 - b) * (1.0 - c) * (1.0 - d)


def run_ka(folder):
    A, B = G.load_gun(folder, "A"), G.load_gun(folder, "B")
    bA, bB = F.base_weight(A["pt_pre"]), F.base_weight(B["pt_pre"])
    agg = aggregate(A, bA)
    print("model cells after summing: %d" % agg["B"].size)
    res = {}
    for world, lns_t, slow in (("P_truth_a", F.lns_true, False), ("P_truth_c", G.lns_true_c, False), ("Q_truth_a_slow_single_muon_path", F.lns_true, True)):
        print("\n================ known answer: %s ================" % world)
        wb = bB * np.exp(lns_t(B["pt_pre"], B["absy_pre"])) * trigger_paths(B["mu_lo"], B["mu_hi"], slow)
        winb = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
        D = {k: x[winb] for k, x in B.items()}
        D["w"] = wb[winb]
        print("  pseudo-data: share with softer < 8 or harder < 13: %.3f" % (D["w"][(D["mu_lo"] < 8) | (D["mu_hi"] < 13)].sum() / D["w"].sum()))
        r = fit_with_error(agg, data_hists(D))
        out = describe("table fit", r, show_table=(world == "P_truth_a"))
        step4 = F.Step4(D, A)
        w_ref, _ = step4(bA * np.exp(lns_t(A["pt_pre"], A["absy_pre"])))
        w4, _ = step4(H.row_weights(A, bA, r))
        print("   mean mass minus 'true spectrum + step 4' (MeV):")
        out["cells"] = H.cells_line("table fit", G.per_cell(A, w4, w_ref))
        res[world] = out
    with open(os.path.join(HERE, "step_table_ka%s.json" % SUFFIX), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def plot(r, dh, agg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    seq = LinearSegmentedColormap.from_list("seq", ["#e7f0fd", "#9ec5f4", "#3987e5", "#184f95", "#0d366b"])
    div = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f2a488", "#c44d1c"])
    cap = 45.0
    edges = np.where(np.isinf(E), cap, E)
    d2 = dh["d3"].reshape(3, NE, NE).sum(0)
    v2 = dh["v3"].reshape(3, NE, NE).sum(0)
    W0 = agg["B"] * np.exp(H.lns(r["par"], r["delta"], agg["x"], agg["iy"]))
    m0 = np.bincount(agg["ilo"] * NE + agg["ihi"], weights=W0, minlength=NE * NE).reshape(NE, NE)
    mfit = np.bincount(agg["ilo"] * NE + agg["ihi"], weights=W0 * r["lev"][agg["blk"]], minlength=NE * NE).reshape(NE, NE)
    mv = np.bincount(agg["ilo"] * NE + agg["ihi"], weights=(W0 * r["lev"][agg["blk"]]) ** 2 * agg["rel2"], minlength=NE * NE).reshape(NE, NE)
    ok = (d2 >= 100.0) & (m0 > 0)
    ratio = np.where(ok, d2 / np.where(m0 > 0, m0, 1.0), np.nan)
    pull = np.where(ok, (d2 - mfit) / np.sqrt(v2 + mv + 1e-300), np.nan)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted})
    fig, axes4 = plt.subplots(2, 2, figsize=(13.6, 12.4), facecolor=surface)
    axes = axes4.flat[:3]
    ticks = [3.5, 8, 13, 17, 22, 30, 40]
    for ax in axes4.flat:
        ax.set_facecolor(surface)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3.5, cap)
        ax.set_ylim(3.5, cap)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("softer muon $p_T$ [GeV]")
        ax.set_ylabel("harder muon $p_T$ [GeV]")
        for t in (8, 13, 17, 22):
            ax.axvline(t, color=muted, lw=0.7, ls=":")
            ax.axhline(t, color=muted, lw=0.7, ls=":")
    a, b, c = axes
    im = a.pcolormesh(edges, edges, ratio.T, cmap=seq, norm=LogNorm(0.01, 1.3), edgecolors=surface, linewidth=0.3)
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.03, label="data / model without efficiency")
    a.set_title("(a) measured: data over (gun x fitted spectrum), fine bins", loc="left", fontsize=10.5, color=ink)
    lev2 = np.full((NE, NE), np.nan)
    for i in range(NE):
        for j in range(NE):
            k = BLK[i] * NB + BLK[j]
            if j >= i and (r["free"][k] or k == REF) and d2[i, j] > 0:
                lev2[i, j] = r["lev"][k]
    im = b.pcolormesh(edges, edges, lev2.T, cmap=seq, norm=LogNorm(0.01, 1.3))
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.03, label="fitted level of the block")
    bounds = [3.5, 7.5, 8.5, 12.5, 13.5, 16.5, 17.5, 21.5, 22.5, cap]
    for i in (0, 2, 4, 6, 8):
        for j in (0, 2, 4, 6, 8):
            k = i * NB + j
            if j >= i and (r["free"][k] or k == REF):
                x, y = np.sqrt(bounds[i] * bounds[i + 1]), np.sqrt(bounds[j] * bounds[j + 1])
                if i == j:
                    x, y = x * 0.93, y * 1.07
                v = r["lev"][k]
                b.text(x, y, ("%.2f" % v) if v >= 0.095 else ("%.3f" % v), ha="center", va="center", fontsize=8.5,
                       color="#ffffff" if v > 0.25 else ink)
    b.set_title("(b) fitted table: one level per block (reference block = 1)", loc="left", fontsize=10.5, color=ink)
    im = c.pcolormesh(edges, edges, pull.T, cmap=div, vmin=-6, vmax=6, edgecolors=surface, linewidth=0.3)
    fig.colorbar(im, ax=c, fraction=0.046, pad=0.03, label="(data - fit) / error")
    c.set_title("(c) what the table leaves: pulls, fine bins", loc="left", fontsize=10.5, color=ink)
    z = axes4.flat[3]
    im = z.pcolormesh(edges, edges, ratio.T, cmap=seq, vmin=0.75, vmax=1.25, edgecolors=surface, linewidth=0.3)
    fig.colorbar(im, ax=z, fraction=0.046, pad=0.03, label="data / model without efficiency (linear scale)")
    z.set_xlim(7.5, cap)
    z.set_ylim(12.5, cap)
    z.set_xticks([8, 13, 17, 22, 30, 40])
    z.set_xticklabels(["8", "13", "17", "22", "30", "40"])
    z.set_yticks([13, 17, 22, 30, 40])
    z.set_yticklabels(["13", "17", "22", "30", "40"])
    z.set_title("(d) panel (a) above the steps, linear scale 0.75 to 1.25", loc="left", fontsize=10.5, color=ink)
    fig.suptitle("J/$\\psi$ in the 2012 DoubleMuParked data: the trigger efficiency as a table of steps. Probe of 2026-11-28, sandbox numbers, not to be quoted.",
                 x=0.01, ha="left", fontsize=11.5, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=125, facecolor=surface)


def run_data(folder):
    A, B = G.load_gun(folder, "A"), G.load_gun(folder, "B")
    M = {k: np.concatenate([A[k], B[k]]) for k in A}
    b = F.base_weight(M["pt_pre"], copies=2)
    agg = aggregate(M, b)
    D = P2.load_data()
    dh = data_hists(D)
    print("model cells after summing: %d ; data signal %.0f" % (agg["B"].size, D["w"].sum()))
    r = fit_with_error(agg, dh)
    res = {"all_data": describe("all data", r)}
    for h in (0, 1):
        rh = fit_with_error(agg, data_hists(D, D["half"] == h))
        res["half_%d" % h] = describe("half %d of the data" % h, rh, show_table=False)
    # where the chi2 comes from: by block (softer block, harder block), bins outside the strips
    ilo3, ihi3 = (np.arange(3 * NE * NE) // NE) % NE, np.arange(3 * NE * NE) % NE
    used = (dh["d3"] >= 100.0) & ~STRIP[ilo3] & ~STRIP[ihi3]
    kb = BLK[ilo3] * NB + BLK[ihi3]
    c2 = np.bincount(kb[used], weights=r["pull3"][used] ** 2, minlength=NB * NB)
    nb = np.bincount(kb[used], minlength=NB * NB)
    print("\n chi2 by block (bins): " + " ; ".join("%s/%s %.0f (%d)" % (BNAME[k // NB], BNAME[k % NB], c2[k], nb[k]) for k in np.flatnonzero(nb > 0)))
    res["chi2_by_block"] = {"softer %s, harder %s" % (BNAME[k // NB], BNAME[k % NB]): [q(c2[k], 5), int(nb[k])] for k in np.flatnonzero(nb > 0)}
    plot(r, dh, agg, os.path.join(HERE, "step_table_data%s.png" % SUFFIX))
    step4 = F.Step4(D, M)
    w4, _ = step4(H.row_weights(M, b, r))
    spec2, _ = G.fit_quad(D, M, b, 10.0, 15.0, F.Y3)
    w_ref, _ = step4(b * np.exp(spec2.with_mode("freeze").lns(M["pt_pre"], M["absy_pre"])))
    print("\n mean mass minus attempt 2 with (10, 15), freeze (MeV):")
    res["cells_minus_attempt_2"] = H.cells_line("table fit", G.per_cell(M, w4, w_ref))
    print("       every cell: " + " ".join("%+.3f" % v for _, v in sorted(G.per_cell(M, w4, w_ref).items())) + " ; all pairs %+.4f" % F.paired(M, w4, w_ref)[0])
    for dd in (-0.5, 0.5):
        w, _ = step4(H.row_weights(M, b, r, r["delta"] + dd))
        res["delta_shifted_%+g" % dd] = H.cells_line("table fit, delta %+g" % dd, G.per_cell(M, w, w_ref))
    with open(os.path.join(HERE, "step_table_data%s.json" % SUFFIX), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


ESTIMATOR, SUFFIX = "alternating", ""

if __name__ == "__main__":
    # ka / data: attempt 4a (alternating fit).  ka2 / data2: attempt 4b (chi2 of the fine table minimised directly);
    # their outputs are written with the suffix _4b.
    mode = sys.argv[1]
    if mode.endswith("2"):
        ESTIMATOR, SUFFIX = "ls", "_4b"
    {"ka": run_ka, "data": run_data}[mode.rstrip("2")](sys.argv[2])

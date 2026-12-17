# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the Z pairs of the data over the model in the two muon pT, as a
figure of the kind of probes/2026-11-27_jpsi_spectrum_from_data/step_table_data_4b.png, and the pT boundary of the
Z charge statistic read from it by two rules.

Asked by Ziqing (2026-11-28): "is 35 GeV a step of the Z?  draw it as for the J/psi, with the 1% tolerance at 25".

 model    ZTG1-r through the kernel, weight A (ATLAS coefficients) x T (pair pT, |y|) of z_weight_recipe_v2.npz.
          U (the table in the two muon pT) is what the figure measures, so it is left out of the denominator.
 data     opposite-sign pairs minus k x same-sign pairs (k per cell, from the same-sign template probe).
 model and data are normalised with the total of the model WITH U (the two tables were fitted by turns).

Three batches of 24 files.  The first uses the seed of z_weights_v2.py, so that the closure chi2 along the softer
muon in U's own bins must come out as that run's (check C0).  The other two use new sandbox seeds.

The rule written on 2026-11-21 (task_book/OTUS_PROJECT_PREREG_PROPOSAL_CHARGE_STATISTIC_IN_TWO_PT_CLASSES):
"P is the lowest pT from which the ratio is flat within the statistical errors (99.7%, corrected for the number
of bins), rounded up to 1 GeV."  It does not say how wide the bins are nor which test.  Both are tried:
   bins    1 GeV (8 to 50, then 50-55, 55-60)  and the coarse ones of z_weights.py (2 GeV to 22, then 25, 30, ...)
   test A  every bin from P up within z(N) errors of their weighted mean, z(N) such that N bins together cover 99.7%
   test B  chi2 of the bins from P up against their weighted mean, p >= 0.003
The tolerance reading: lowest P from which every bin's central value is within 1% of the weighted mean of the bins
from P up.

Written before looking (2026-11-28, 14:05):
 F1  the answer of the written rule depends on the bin width: coarse bins give 30 or 35 GeV, 1 GeV bins give a
     lower P by at least 3 GeV in at least one of the two tests.  Probability 0.6.
 F2  the 1% tolerance gives P between 22 and 26 GeV with either binning.  Probability 0.6.
 F3  no step: above 8 GeV the largest jump between neighbouring 1 GeV bins is below 4% (the J/psi steps are
     factors of 40).  Probability 0.8.
 F4  after U, fewer than 2% of the fine bins (2 x 2.5 GeV, at least 100 pairs) have a pull beyond 3.  Probability 0.4
     (U is constant in bins up to 5 GeV wide).

usage: python -B z_softer_muon_turn_on.py run      (GPU; writes z_softer_muon_turn_on.npz)
       python -B z_softer_muon_turn_on.py read     (writes z_softer_muon_turn_on.json)
       python -B z_softer_muon_turn_on.py plot     (writes z_softer_muon_turn_on.png)
"""
import gc
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "z_softer_muon_turn_on")

LO_1 = np.concatenate([[3.5, 6.0], np.arange(8.0, 50.5, 1.0), [55.0, 60.0]])          # softer muon, one dimension
LO_2 = np.concatenate([[3.5, 6.0], np.arange(8.0, 50.5, 2.0), [55.0, 60.0, 70.0]])    # softer muon, two dimensions
HI_2 = np.concatenate([[8.0, 13.0, 17.0, 20.0], np.arange(22.5, 60.1, 2.5), [65.0, 70.0, 80.0, 100.0]])
COARSE = np.array([8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40, 45, 50, 60], dtype=np.float64)
LEVEL = 0.997


def run():
    import torch
    import z_weights as Z1
    import z_weights_v2 as Z2
    with open(os.path.join(Z1.ROOT, "probes", "2026-11-28_z_angular_coefficients", "coefficients.json"), encoding="utf-8") as f:
        tab = json.load(f)
    rec = np.load(os.path.join(HERE, "z_weight_recipe_v2.npz"))
    T, TX, U, k_cell = rec["T"], rec["T_x"], rec["U"], rec["k_same_sign_per_cell"]
    files = sorted(glob.glob(os.path.join(Z1.DATA, "part_*.bin")))
    NU = Z2.NLO * Z2.NHI
    h2 = lambda lo, hi, w=None: np.histogram2d(lo, hi, bins=(LO_2, HI_2), weights=w)[0]
    h1 = lambda lo, w=None: np.histogram(lo, bins=LO_1, weights=w)[0].astype(np.float64)
    hu = lambda lo, hi, w=None: np.bincount(Z2.ubin(lo, hi), weights=w, minlength=NU).astype(np.float64)

    d_os, d_ss = Z2.data_pairs("dimuon_pairs_v1"), Z2.data_pairs("dimuon_pairs_ss_v1")
    kss = k_cell[d_ss["row"]]
    out = {"d2": h2(d_os["lo"], d_os["hi"]) - h2(d_ss["lo"], d_ss["hi"], kss), "vd2": h2(d_os["lo"], d_os["hi"]) + h2(d_ss["lo"], d_ss["hi"], kss ** 2),
           "d1": h1(d_os["lo"]) - h1(d_ss["lo"], kss), "vd1": h1(d_os["lo"]) + h1(d_ss["lo"], kss ** 2),
           "du": hu(d_os["lo"], d_os["hi"]) - hu(d_ss["lo"], d_ss["hi"], kss), "vdu": hu(d_os["lo"], d_os["hi"]) + hu(d_ss["lo"], d_ss["hi"], kss ** 2),
           "d_total": np.array(d_os["lo"].size - kss.sum())}
    print("data: opposite-sign %d, same-sign %d, signal %.0f" % (d_os["lo"].size, d_ss["lo"].size, out["d_total"]))
    for n in ("AT", "ATU"):
        out.update({"m2_" + n: np.zeros_like(out["d2"]), "vm2_" + n: np.zeros_like(out["d2"]), "m1_" + n: np.zeros_like(out["d1"]),
                    "vm1_" + n: np.zeros_like(out["d1"]), "mu_" + n: np.zeros(NU), "vmu_" + n: np.zeros(NU), "total_" + n: np.zeros(())})
    Z1.GG.setup()
    for b, seed in enumerate((74230901, 74240902, 74240903)):
        a = Z1.rows(files[24 * b:24 * (b + 1)])
        g = Z2.gen_of(a)
        gy = np.clip(np.searchsorted(Z1.Y_E, g["absy"], side="right") - 1, 0, Z1.NY - 1)
        gx, t = np.log1p(g["pt"]), np.ones(a.shape[0])
        for j in range(Z1.NY):
            m = gy == j
            t[m] = np.interp(gx[m], TX[:, j], T[:, j])
        w = {"AT": Z1.angular(a, tab["ATLAS_regularised"], rec["own_ATLAS"]) * t}
        w["ATU"] = w["AT"] * U[Z2.ubin(g["lo"], g["hi"])]
        kp = Z2.kernel_pairs(Z1.pool_of(a), [seed])
        for n in ("AT", "ATU"):
            ww = w[n][kp["idx"]]
            out["m2_" + n] += h2(kp["lo"], kp["hi"], ww)
            out["vm2_" + n] += h2(kp["lo"], kp["hi"], ww * ww)
            out["m1_" + n] += h1(kp["lo"], ww)
            out["vm1_" + n] += h1(kp["lo"], ww * ww)
            if b == 0:
                out["mu_" + n] += hu(kp["lo"], kp["hi"], ww)
                out["vmu_" + n] += hu(kp["lo"], kp["hi"], ww * ww)
            out["total_" + n] += ww.sum()
        print("batch %d (seed %d): rows %d, selected pair-draws %d, model with U over data %.5f (running total / batches)" % (
            b, seed, a.shape[0], kp["idx"].size, out["total_ATU"] / (b + 1) / out["d_total"]))
        del a, g, w, kp
        gc.collect()
        torch.cuda.empty_cache()
    np.savez(OUT + ".npz", U=U, lo_u=Z2.LO_E, hi_u=Z2.HI_E, **out)


def rebin(edges, new, *arrays):
    idx = np.searchsorted(edges, new)
    if not np.allclose(edges[idx], new):
        raise RuntimeError("the coarse edges are not edges of the fine bins")
    return [np.add.reduceat(x, idx[:-1])[:len(new) - 1] if idx[-1] == len(edges) - 1 else np.array([x[i:j].sum() for i, j in zip(idx[:-1], idx[1:])]) for x in arrays]


def ratio_of(d, vd, m, vm, s):
    r = d / (s * m)
    return r, r * np.sqrt(vd / d ** 2 + vm / m ** 2)


def scan(edges, r, e):
    """For every lower edge P: the bins from P up against their weighted mean."""
    from scipy.stats import chi2, norm
    rows = []
    for i in range(len(r) - 2):
        rr, ee = r[i:], e[i:]
        n = rr.size
        plateau = float(np.sum(rr / ee ** 2) / np.sum(1.0 / ee ** 2))
        pull = (rr - plateau) / ee
        z = float(norm.isf((1.0 - LEVEL ** (1.0 / n)) / 2.0))
        c2 = float(np.sum(pull ** 2))
        rows.append({"P": float(edges[i]), "bins": int(n), "plateau": plateau, "largest_pull": float(np.abs(pull).max()), "z_for_the_bins": z,
                     "test_A": bool(np.abs(pull).max() <= z), "chi2": c2, "p": float(chi2.sf(c2, n - 1)), "test_B": bool(chi2.sf(c2, n - 1) >= 1.0 - LEVEL),
                     "largest_departure": float(np.abs(rr / plateau - 1.0).max()), "within_1_percent": bool(np.abs(rr / plateau - 1.0).max() <= 0.01)})
    first = lambda key: next((x["P"] for x in rows if x[key]), None)
    return {"rows": rows, "P_test_A": first("test_A"), "P_test_B": first("test_B"), "P_one_percent": first("within_1_percent")}


def read():
    z = np.load(OUT + ".npz")
    s = float(z["d_total"] / z["total_ATU"])
    res = {"normalisation_data_over_model_with_U": s}
    # C0: the first batch has the seed of z_weights_v2.py; the closure along the softer muon in U's bins must be that run's
    nlo, nhi = len(z["lo_u"]) - 1, len(z["hi_u"]) - 1
    x, y, v = (z[k].reshape(nlo, nhi).sum(axis=1) for k in ("du", "mu_ATU", "vdu"))
    y = y * x.sum() / y.sum()
    use = x > 50.0
    c0 = float(np.sum((x - y)[use] ** 2 / np.clip(v[use], 1.0, None)))
    with open(os.path.join(HERE, "z_weights_v2.json"), encoding="utf-8") as f:
        ref = json.load(f)["ATLAS"]["closure"]["softer_muon_pt"]
    res["C0_closure_softer_muon"] = {"here": [c0, int(use.sum())], "z_weights_v2": ref, "pass": bool(abs(c0 - ref[0]) <= 0.02 * max(ref[0], 1.0) and int(use.sum()) == ref[1])}
    print("C0  closure along the softer muon, first batch: %.3f / %d ; z_weights_v2: %.3f / %d ; %s" % (c0, use.sum(), ref[0], ref[1], "pass" if res["C0_closure_softer_muon"]["pass"] else "FAIL"))
    keep = LO_1[:-1] >= 8.0
    e1 = LO_1[np.concatenate([keep, [True]])]
    d, vd, m, vm = (z[k][keep] for k in ("d1", "vd1", "m1_AT", "vm1_AT"))
    for name, edges, arr in (("1_GeV", e1, (d, vd, m, vm)), ("coarse", COARSE, rebin(e1, COARSE, d, vd, m, vm))):
        r, e = ratio_of(*arr, s)
        sc = scan(edges, r, e)
        res[name] = {"edges": edges.tolist(), "ratio": r.tolist(), "error": e.tolist(), "signal_pairs": arr[0].tolist(), **sc}
        print("\n=== %s bins: data's signal over model (A x T) along the softer muon ===" % name)
        print("  P  bins  ratio   error   plateau  largest pull / z(N)   chi2/ndf        p     largest departure   A B 1%")
        for i, x in enumerate(sc["rows"]):
            print("%5.1f %3d  %.4f  %.4f   %.4f   %5.2f / %.2f      %7.1f/%-3d %8.1e   %.4f             %s %s %s" % (
                x["P"], x["bins"], r[i], e[i], x["plateau"], x["largest_pull"], x["z_for_the_bins"], x["chi2"], x["bins"] - 1, x["p"], x["largest_departure"],
                "y" if x["test_A"] else "-", "y" if x["test_B"] else "-", "y" if x["within_1_percent"] else "-"))
        print("  lowest P: test A %s, test B %s, within 1%% %s" % (sc["P_test_A"], sc["P_test_B"], sc["P_one_percent"]))
    lvl = next(x["plateau"] for x in res["coarse"]["rows"] if x["P"] == 30.0)
    rel = np.array(res["coarse"]["ratio"]) / lvl
    res["level_above_30"] = lvl
    res["coarse_relative_to_the_level_above_30"] = {"lower_edges": COARSE[:-1].tolist(), "ratio": rel.tolist(), "error": (np.array(res["coarse"]["error"]) / lvl).tolist()}
    with open(os.path.join(HERE, "z_weights.json"), encoding="utf-8") as f:
        v1 = json.load(f)["softer_muon_ratio"]
    res["first_version_T_alone_normalised_above_30"] = v1
    print("\nrelative to the weighted mean above 30 GeV (%.4f); second line: z_weights.py (T fitted alone, step function), its own normalisation above 30" % lvl)
    print("  lower edge : " + " ".join("%6.0f" % x for x in COARSE[:-1]))
    print("  T and U    : " + " ".join("%6.3f" % x for x in rel))
    print("  T alone    : " + " ".join("%6.3f" % x for x in v1["ratio"][2:]))
    r, e = np.array(res["1_GeV"]["ratio"]), np.array(res["1_GeV"]["error"])
    jump = np.abs(np.diff(r)) / r[:-1]
    res["largest_jump_between_neighbouring_1_GeV_bins"] = {"value": float(jump.max()), "at": float(e1[1:-1][int(jump.argmax())])}
    print("\nlargest jump between neighbouring 1 GeV bins above 8 GeV: %.3f at %.0f GeV" % (jump.max(), e1[1:-1][int(jump.argmax())]))
    ok = (z["d2"] >= 100.0) & (z["m2_ATU"] > 0)
    pull = (z["d2"] - s * z["m2_ATU"])[ok] / np.sqrt(z["vd2"][ok] + s * s * z["vm2_ATU"][ok])
    res["fine_bins_after_U"] = {"bins": int(ok.sum()), "beyond_3": int((np.abs(pull) > 3).sum()), "chi2": float(np.sum(pull ** 2)), "rms_pull": float(np.sqrt(np.mean(pull ** 2)))}
    print("after U, fine bins with at least 100 pairs: %d ; pulls beyond 3: %d ; rms of the pulls %.2f" % (ok.sum(), (np.abs(pull) > 3).sum(), np.sqrt(np.mean(pull ** 2))))
    with open(OUT + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    z = np.load(OUT + ".npz")
    with open(OUT + ".json", encoding="utf-8") as f:
        res = json.load(f)
    s = res["normalisation_data_over_model_with_U"]
    ink, muted, surface, blue, warm = "#0b0b0b", "#52514e", "#fcfcfb", "#184f95", "#c44d1c"
    seq = LinearSegmentedColormap.from_list("seq", ["#e7f0fd", "#9ec5f4", "#3987e5", "#184f95", "#0d366b"])
    div = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f2a488", "#c44d1c"])
    p_rule, p_tol = 35.0, 25.0          # the two candidates of the report of 2026-11-28 (06:45); NOTE.md says what became of them
    grey2 = "#8a8983"
    ok = (z["d2"] >= 100.0) & (z["m2_AT"] > 0)
    ratio = np.where(ok, z["d2"] / np.where(z["m2_AT"] > 0, s * z["m2_AT"], 1.0), np.nan)
    pull = np.where(ok, (z["d2"] - s * z["m2_ATU"]) / np.sqrt(z["vd2"] + s * s * z["vm2_ATU"] + 1e-300), np.nan)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted})
    fig = plt.figure(figsize=(13.6, 17.2), facecolor=surface)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.72])
    two = [fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1)]
    xt, yt = [3.5, 8, 13, 17, 25, 35, 50, 70], [13, 17, 25, 35, 50, 70, 100]
    for ax in two:
        ax.set_facecolor(surface)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3.5, 70.0)
        ax.set_ylim(13.0, 100.0)
        ax.set_xticks(xt)
        ax.set_xticklabels([str(t) for t in xt])
        ax.set_yticks(yt)
        ax.set_yticklabels([str(t) for t in yt])
        ax.minorticks_off()
        ax.set_xlabel("softer muon $p_T$ [GeV]")
        ax.set_ylabel("harder muon $p_T$ [GeV]")
        for t in (8, 13, 17, 22):
            ax.axvline(t, color=muted, lw=0.7, ls=":")
            if t >= 13:
                ax.axhline(t, color=muted, lw=0.7, ls=":")
        for t in (p_tol, p_rule):
            ax.axvline(t, color=grey2, lw=1.0, ls="--")
    a, b, c, d = two
    im = a.pcolormesh(LO_2, HI_2, ratio.T, cmap=seq, norm=LogNorm(0.01, 1.3), edgecolors=surface, linewidth=0.3)
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.03, label="data / model without efficiency")
    a.set_title("(a) measured: data over (PYTHIA x A x T), fine bins, the J/$\\psi$ figure's colour scale", loc="left", fontsize=10.5, color=ink)
    nlo, nhi = len(z["lo_u"]) - 1, len(z["hi_u"]) - 1
    u, du = z["U"].reshape(nlo, nhi), z["du"].reshape(nlo, nhi)
    lo_e, hi_e = np.minimum(z["lo_u"], 70.0), np.clip(z["hi_u"], 13.0, 100.0)
    im = b.pcolormesh(lo_e, hi_e, np.where(du > 50.0, u, np.nan).T, cmap=seq, vmin=0.75, vmax=1.05, edgecolors=surface, linewidth=0.3)
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.03, label="U (linear scale)")
    for i in range(nlo):
        for j in range(nhi):
            if du[i, j] > 50.0 and lo_e[i + 1] > lo_e[i] and hi_e[j + 1] > hi_e[j]:
                b.text(np.sqrt(lo_e[i] * lo_e[i + 1]), np.sqrt(hi_e[j] * hi_e[j + 1]), "%.2f" % u[i, j], ha="center", va="center", fontsize=6.3,
                       rotation=90 if 14.0 <= lo_e[i] < 25.0 else 0, color="#ffffff" if u[i, j] > 0.9 else ink)
    b.set_title("(b) fitted table U, one level per bin of the two muon $p_T$", loc="left", fontsize=10.5, color=ink)
    im = c.pcolormesh(LO_2, HI_2, pull.T, cmap=div, vmin=-6, vmax=6, edgecolors=surface, linewidth=0.3)
    fig.colorbar(im, ax=c, fraction=0.046, pad=0.03, label="(data - model with U) / error")
    c.set_title("(c) what the table leaves: pulls, fine bins", loc="left", fontsize=10.5, color=ink)
    im = d.pcolormesh(LO_2, HI_2, ratio.T, cmap=seq, vmin=0.75, vmax=1.05, edgecolors=surface, linewidth=0.3)
    fig.colorbar(im, ax=d, fraction=0.046, pad=0.03, label="data / model without efficiency (linear scale)")
    d.set_xlim(7.5, 70.0)
    d.set_title("(d) panel (a) from 8 GeV up, linear scale 0.75 to 1.05", loc="left", fontsize=10.5, color=ink)

    one, co = res["1_GeV"], res["coarse"]
    lvl, plateau = res["level_above_30"], 1.0
    v1 = res["first_version_T_alone_normalised_above_30"]
    v1_e = np.array(v1["lower_edges"] + [45.0])
    e1, ec = np.array(one["edges"]), np.array(co["edges"])
    sub = gs[2, :].subgridspec(1, 2, width_ratios=[0.8, 1.2], wspace=0.16)
    for k, (x0, y0, y1, title) in enumerate(((8.0, 0.74, 1.03, "(e) along the softer muon, all harder muons; mean above 30 GeV = 1"),
                                             (16.0, 0.935, 1.025, "(f) the same from 16 GeV up: no plateau"))):
        ax = fig.add_subplot(sub[0, k])
        ax.set_facecolor(surface)
        ax.axhspan(plateau * 0.99, plateau * 1.01, color="#e4e3df", lw=0)
        ax.axhline(plateau, color=muted, lw=0.9)
        ax.errorbar(0.5 * (e1[1:] + e1[:-1]), np.array(one["ratio"]) / lvl, yerr=np.array(one["error"]) / lvl, fmt="o", ms=3.6, color=blue, ecolor=blue,
                    elinewidth=0.9, capsize=0, zorder=3, label="T and U fitted by turns, 1 GeV bins (5 GeV above 50)")
        if k == 1:
            for lo, hi, r, e in zip(ec[:-1], ec[1:], np.array(co["ratio"]) / lvl, np.array(co["error"]) / lvl):
                ax.fill_between([lo, hi], r - e, r + e, color=blue, alpha=0.22, lw=0, zorder=2)
                ax.plot([lo, hi], [r, r], color=blue, lw=1.2, zorder=2)
            ax.fill_between([], [], [], color=blue, alpha=0.22, lw=0, label="the same in coarse bins, value $\\pm$ error")
            ax.errorbar(0.5 * (v1_e[1:] + v1_e[:-1])[2:], v1["ratio"][2:], yerr=v1["error"][2:], fmt="s", ms=5.5, mfc=surface, mec=warm, ecolor=warm, elinewidth=1.0,
                        capsize=0, zorder=4, label="T fitted alone (the table of the last report), coarse bins")
        for t, lab in ((p_tol, "%g GeV (1%% tolerance)" % p_tol), (p_rule, "%g GeV (written rule)" % p_rule)):
            ax.axvline(t, color=grey2, lw=1.1, ls="--")
            if k == 1:
                ax.text(t + 0.4, y1 - 0.003, lab, color=ink, fontsize=9, va="top", ha="left")
        ax.axvline(8.0, color=muted, lw=0.7, ls=":")
        ax.set_xlim(x0 - (2.0 if k == 0 else 0.0), 60.0)
        ax.set_ylim(y0, y1)
        ax.set_xlabel("softer muon $p_T$ [GeV]")
        ax.set_ylabel("data / model without efficiency")
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10.5, color=ink)
        if k == 1:
            ax.text(16.4, 1.0088, "band: mean above 30 GeV $\\pm$ 1%", color=muted, fontsize=9, ha="left", va="top")
            ax.legend(loc="lower right", frameon=False, fontsize=9)
        else:
            ax.text(8.4, 0.985, "nothing below 8 GeV", color=muted, fontsize=9, rotation=90, va="top", ha="left")
    fig.suptitle("Z in the 2012 DoubleMuParked data: data over model in the two muon $p_T$, and the boundary of the charge statistic's $p_T$ classes.\n"
                 "Dashed: the two candidate boundaries, 25 and 35 GeV. Dotted: the J/$\\psi$ trigger steps (8, 13, 17, 22 GeV). Probe of 2026-11-28, sandbox numbers, not to be quoted.",
                 x=0.01, ha="left", fontsize=11.5, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT + ".png", dpi=125, facecolor=surface)


if __name__ == "__main__":
    {"run": run, "read": read, "plot": plot}[sys.argv[1]]()

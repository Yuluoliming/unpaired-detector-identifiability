# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): the pT boundary of the Z charge statistic from the slope of the measured
efficiency curve, instead of "where the curve is flat".

Why: z_softer_muon_turn_on.py showed that the ratio data / model along the softer muon has no plateau, so the rule
of 2026-11-21 ("flat within the statistical errors") has no answer that does not depend on the bin width.  The
derivation of that day (LIT3 first read, 4.6; a hypothesis, not reviewed) gives something that can be computed.

 A stage (trigger level, selection) accepts on a measured curvature q/pT + b, b = d_stage / 45 GeV being that
 stage's own curvature offset.  Whatever the shape of its efficiency E(curvature):
       eps_q(pT) = E(1/pT + q b)    =>    eps+/eps- - 1 = delta(pT) = -(2 d_stage / 45) pT^2 L(pT),
       L(pT) = d ln(eps) / d pT,  the logarithmic slope of the curve, which is measured without the charge.
 A pair gets the weight 1 + [delta(mu+) - delta(mu-)] / 2 and the charge statistic Q = <u>, u = 1/pT+ - 1/pT-,
 moves by Cov(u, [delta(mu+) - delta(mu-)] / 2).  In units of d (Q moves by 2 d / 45 when both muons are in
 the same group):
       shift of d  =  K x d_stage ,     K = (1/2) Cov(u, pT-^2 L(pT-) - pT+^2 L(pT+)).
 Criterion: |K| x d_stage <= 0.32 x (statistical error of d from the high class): in quadrature 5% more, the line
 used elsewhere in the project.  Read the other way: d_stage_max(P) = 0.32 sigma_d / |K|, the largest offset of
 the stage that the high class (softer muon >= P) tolerates.

 L comes from the 1 GeV points of z_softer_muon_turn_on.json: a straight line through ln(ratio) in each segment
 (8-12-16-20-25-30-35-40-45-50-60 GeV), fitted independently, zero above 60 GeV.  The WHOLE slope is treated as
 an efficiency, although part of it above 25 GeV may be the shape of the Jacobian peak (not separated).
 Three readings of K: the slope acts on both muons; on the softer muon only; on both, negative slopes set to 0.
 d_stage_max uses the largest |K| of the three, plus its error from the errors of the slopes.

 Pairs: opposite-sign data pairs, 81-101 GeV, exactly two muons, the six cells of the fit; classes BB (both
 |eta| < 1.2) and EE (both above).  u enters only through covariances and its spread: the value of the charge
 statistic is not computed, printed or stored (decision of 2026-11-22).

Written before looking (2026-11-28, 14:30):
 A1  at P = 25 GeV the tolerated offset is between 2e-3 and 2e-2 in both classes (enough for the barrel prior
     2e-3, not for the endcap prior 2e-2).  Probability 0.5.
 A2  the tolerated offset grows by at least a factor 2 between P = 20 and P = 35 GeV.  Probability 0.5.
 A3  no P up to 40 GeV tolerates 5e-2 (the largest alignment correction in the literature, |eta| > 2.1) in the EE
     class.  Probability 0.6.

usage: python -B z_boundary_from_slope.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEG = np.array([8, 12, 16, 20, 25, 30, 35, 40, 45, 50, 60], dtype=np.float64)
LINE, PT_REF, BARREL = 0.32, 45.0, 1.2
SIZES = {"prior of d, barrel": 2e-3, "prior of d, endcap": 2e-2, "largest alignment correction in the literature (|eta| > 2.1)": 5e-2}


def slopes():
    with open(os.path.join(HERE, "z_softer_muon_turn_on.json"), encoding="utf-8") as f:
        one = json.load(f)["1_GeV"]
    e, r, er = np.array(one["edges"]), np.array(one["ratio"]), np.array(one["error"])
    c, y, w = 0.5 * (e[1:] + e[:-1]), np.log(r), (r / er) ** 2
    L, sL = np.zeros(len(SEG) - 1), np.zeros(len(SEG) - 1)
    for s, (lo, hi) in enumerate(zip(SEG[:-1], SEG[1:])):
        m = (e[:-1] >= lo) & (e[1:] <= hi)
        A = np.stack([np.ones(m.sum()), c[m]], axis=1)
        cov = np.linalg.inv(A.T @ (A * w[m][:, None]))
        L[s], sL[s] = (cov @ A.T @ (w[m] * y[m]))[1], np.sqrt(cov[1, 1])
    return L, sL


def pairs():
    import z_weights as Z1
    cols = {k: [] for k in ("ptp", "etap", "ptm", "etam")}
    for p in sorted(glob.glob(os.path.join(Z1.ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1", "part-*.npz"))):
        with np.load(p) as d:
            k = (d["m"] >= 81.0) & (d["m"] < 101.0) & (d["nMuon"] == 2)
            p1, e1, p2, e2 = (d[x][k].astype(np.float64) for x in ("pt1", "eta1", "pt2", "eta2"))
            first = d["q1"][k] > 0
        ok = np.isin(np.asarray(Z1.grid.assign(p1, e1, p2, e2)["cell"]), Z1.CELLS)
        for key, v in (("ptp", np.where(first, p1, p2)), ("etap", np.where(first, e1, e2)), ("ptm", np.where(first, p2, p1)), ("etam", np.where(first, e2, e1))):
            cols[key].append(v[ok])
    return {k: np.concatenate(v) for k, v in cols.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    L, sL = slopes()
    print("logarithmic slope of the curve, per GeV, by segment:")
    for lo, hi, a, b in zip(SEG[:-1], SEG[1:], L, sL):
        print("   %2.0f-%2.0f GeV: %+.4f +- %.4f" % (lo, hi, a, b))
    d = pairs()
    u = 1.0 / d["ptp"] - 1.0 / d["ptm"]
    soft_is_plus = d["ptp"] < d["ptm"]
    lo = np.minimum(d["ptp"], d["ptm"])
    seg = lambda pt: np.clip(np.searchsorted(SEG, pt, side="right") - 1, -1, len(SEG) - 1)
    sp, sm = seg(d["ptp"]), seg(d["ptm"])
    ns = len(SEG) - 1
    bp, bm = np.abs(d["etap"]) < BARREL, np.abs(d["etam"]) < BARREL
    res = {"segments": SEG.tolist(), "slope": L.tolist(), "slope_error": sL.tolist(), "line": LINE, "sizes": SIZES, "classes": {}}
    for name, cls in (("BB", bp & bm), ("EE", ~bp & ~bm)):
        rows = []
        for P in np.arange(10.0, 45.5, 1.0):
            k = cls & (lo >= P)
            uu, n = u[k] - u[k].mean(), int(k.sum())
            sig_d = float(uu.std() / np.sqrt(n) * PT_REF / 2.0)
            # coefficient of every segment's slope: both muons, softer muon only
            kb, ks = np.zeros(ns), np.zeros(ns)
            for s in range(ns):
                gp = np.where(sp[k] == s, d["ptp"][k] ** 2, 0.0)
                gm = np.where(sm[k] == s, d["ptm"][k] ** 2, 0.0)
                kb[s] = 0.5 * np.mean(uu * (gm - gp))
                ks[s] = 0.5 * np.mean(uu * (np.where(soft_is_plus[k], 0.0, gm) - np.where(soft_is_plus[k], gp, 0.0)))
            K = {"both": float(kb @ L), "softer": float(ks @ L), "both_no_negative": float(kb @ np.clip(L, 0.0, None))}
            sK = {"both": float(np.sqrt(np.sum((kb * sL) ** 2))), "softer": float(np.sqrt(np.sum((ks * sL) ** 2))), "both_no_negative": float(np.sqrt(np.sum((kb * sL * (L > 0)) ** 2)))}
            worst = max(K, key=lambda x: abs(K[x]))
            # added after the first run (14:40): the same with the slopes above 40 GeV set to zero, and the terms of the sum
            low = SEG[:-1] < 40.0
            k40, s40 = float(kb[low] @ L[low]), float(np.sqrt(np.sum((kb[low] * sL[low]) ** 2)))
            rows.append({"P": float(P), "pairs": n, "share": float(n / cls.sum()), "sigma_d": sig_d, "K": K, "K_error": sK, "worst": worst,
                         "d_stage_max": LINE * sig_d / abs(K[worst]), "d_stage_max_low": LINE * sig_d / (abs(K[worst]) + sK[worst]),
                         "terms_both": (kb * L).tolist(), "K_below_40": k40, "K_below_40_error": s40,
                         "d_stage_max_below_40": LINE * sig_d / abs(k40) if k40 else None, "d_stage_max_below_40_low": LINE * sig_d / (abs(k40) + s40) if k40 + s40 else None})
        res["classes"][name] = rows
        print("\n=== class %s (%d pairs) ===" % (name, cls.sum()))
        print("   P   share  sigma_d    K both (error)        K softer only   K both, no negative   tolerated offset of the stage (with K + 1 error)")
        for r in rows:
            if r["P"] % 5 == 0 or 20 <= r["P"] <= 40:
                print(" %4.0f  %.3f  %.2e  %+.5f (%.5f)   %+.5f        %+.5f             %.2e  (%.2e)" % (
                    r["P"], r["share"], r["sigma_d"], r["K"]["both"], r["K_error"]["both"], r["K"]["softer"], r["K"]["both_no_negative"], r["d_stage_max"], r["d_stage_max_low"]))
        print("   the terms of K (both muons) by segment of the slope, and K with the slopes above 40 GeV set to zero:")
        print("      P  " + " ".join("%7s" % ("%.0f-%.0f" % (a, b)) for a, b in zip(SEG[:-1], SEG[1:])) + " |  K below 40 (error)   tolerated offset (with K + 1 error)")
        for r in rows:
            if r["P"] in (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0):
                tol = ("%.2e  (%.2e)" % (r["d_stage_max_below_40"], r["d_stage_max_below_40_low"])) if r["d_stage_max_below_40"] else "no slope left: any"
                print("   %4.0f  " % r["P"] + " ".join("%+7.4f" % x for x in r["terms_both"]) + " |  %+.5f (%.5f)   %s" % (r["K_below_40"], r["K_below_40_error"], tol))
        for label, size in SIZES.items():
            okp = [r["P"] for r in rows if r["d_stage_max_low"] >= size]
            run = next((p for p in okp if all(q in okp for q in np.arange(p, 45.5, 1.0))), None)
            res.setdefault("lowest_P", {}).setdefault(name, {})[label] = {"size": size, "lowest_P_from_which_all_P_pass": run, "any_P_that_passes": okp[:1]}
            print("   %s = %.0e: lowest P from which every P up to 45 passes: %s ; first P that passes at all: %s" % (label, size, run, okp[:1]))
    with open(os.path.join(HERE, "z_boundary_from_slope.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    plot(res)


def plot(res):
    """Summary figure: (a) this script; (b) z_u_boundary_scan.json when it exists."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, surface, blue, warm, grey = "#0b0b0b", "#52514e", "#fcfcfb", "#184f95", "#c44d1c", "#8a8983"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.0, 5.6), facecolor=surface)
    for a in (ax, bx):
        a.set_facecolor(surface)
        a.grid(axis="y", color="#e4e3df", lw=0.6)
        a.set_axisbelow(True)
    for (name, label), col in zip((("BB", "both muons in the barrel"), ("EE", "both muons in the endcap")), (blue, warm)):
        rows = [r for r in res["classes"][name] if r["P"] < 40.0]
        P = [r["P"] for r in rows]
        ax.fill_between(P, [r["d_stage_max_below_40_low"] for r in rows], [r["d_stage_max_below_40"] for r in rows], color=col, alpha=0.2, lw=0)
        ax.plot(P, [r["d_stage_max_below_40"] for r in rows], color=col, lw=2, label=label + ": slopes below 40 GeV")
        ax.plot(P, [r["d_stage_max"] for r in rows], color=col, lw=1.3, ls=":", label=label + ": all slopes, peak region included")
    for label, size in res["sizes"].items():
        ax.axhline(size, color=muted, lw=0.8, ls="--")
        ax.text(10.3, size * 1.06, "%s: %g" % (label.split(" (")[0], size), color=muted, fontsize=8.5, va="bottom")
    ax.set_yscale("log")
    ax.set_xlim(10, 39)
    ax.set_ylim(2.5e-4, 1e-1)
    ax.set_xlabel("boundary P of the charge statistic's high class, softer muon $p_T$ [GeV]")
    ax.set_ylabel("largest stage offset $d_{stage}$ the high class tolerates")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax.set_title("(a) bias of d from the slope of the efficiency, kept below 0.32 statistical errors", loc="left", fontsize=10.5, color=ink)
    path = os.path.join(HERE, "z_u_boundary_scan.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            sc = json.load(f)
        keys = list(sc["shift_in_errors"]["zero"])
        i = 0                                                    # a_g0, the parameter that moves most
        zero = np.array([sc["shift_in_errors"]["zero"][k][i] for k in keys])
        inj = np.array([sc["shift_in_errors"]["a"][k][i] for k in keys])
        xs = np.arange(len(keys))
        bx.plot(xs, np.abs(zero), "o-", color=blue, lw=2, ms=6, label="U closed too early: efficiency above the boundary not described")
        bx.plot(xs, np.abs(inj - zero), "s-", color=warm, lw=2, ms=6, label="U open too far: part of a scale difference of $10^{-3}$ absorbed")
        bx.plot(xs, np.abs(inj), "D-", color=ink, lw=1.3, ms=4.5, label="both together")
        bx.axhline(sc["line"], color=muted, lw=0.8, ls="--")
        bx.text(-0.2, sc["line"] * 1.05, "line: 0.32", color=muted, fontsize=8.5, va="bottom")
        for xv, v in zip(xs, np.abs(inj)):
            bx.text(xv, v * 1.12, "%.2f" % v, ha="center", va="bottom", fontsize=8.5, color=ink)
        bx.set_xticks(xs)
        bx.set_xticklabels([k if k != "all" else "all bins" for k in keys])
        bx.set_yscale("log")
        bx.set_ylim(0.006, 6)
        bx.set_xlabel("boundary up to which the table U is free, softer muon $p_T$ [GeV]")
        bx.set_ylabel("shift of the barrel scale a, in its statistical errors")
        bx.legend(loc="lower left", frameon=False, fontsize=8.5)
        bx.set_title("(b) what the table U costs the fitted scale, against where it is closed", loc="left", fontsize=10.5, color=ink)
    fig.suptitle("Z: two computed readings for the $p_T$ boundary. Probe of 2026-11-28, sandbox numbers, not to be quoted.", x=0.01, ha="left", fontsize=11.5, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(HERE, "z_boundary_summary.png"), dpi=125, facecolor=surface)


if __name__ == "__main__":
    if sys.argv[1:] == ["plot"]:
        with open(os.path.join(HERE, "z_boundary_from_slope.json"), encoding="utf-8") as f:
            plot(json.load(f))
    else:
        main()

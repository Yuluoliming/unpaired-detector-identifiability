# -*- coding: utf-8 -*-
"""Figures of the binned-shape diagnostics: the Z (rn_z_shape) and the J/psi (rn_j_shape) (probe)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-04_remaining_nonclosure")
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, GREEN, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titlesize": 9.5, "axes.titleweight": "bold", "legend.frameon": False})
J = lambda p: json.load(open(os.path.join(HERE, p), encoding="utf-8"))


def ratio(npz, t, cells, lo, hi, cen):
    """(data - background) / model and its error, summed over cells, per bin inside [lo, hi)."""
    mk = (cen > lo) & (cen < hi)
    s = sum(npz["sig_%s_%d" % (t, c)] for c in cells)
    m = sum(npz["model_%s_%d" % (t, c)] for c in cells)
    if "err_%s_%d" % (t, cells[0]) in npz.files:
        e2 = sum(npz["err_%s_%d" % (t, c)] ** 2 for c in cells)
    else:                                                    # the Z file keeps the pulls: error = residual / pull
        e2 = 0.0
        for c in cells:
            r, p = npz["sig_%s_%d" % (t, c)] - npz["model_%s_%d" % (t, c)], npz["pull_%s_%d" % (t, c)]
            e2 = e2 + np.where(np.abs(p) > 1e-12, r / np.where(np.abs(p) > 1e-12, p, 1.0), 0.0) ** 2
    return cen[mk], (s / m)[mk], (np.sqrt(e2) / m)[mk]


def z_figure():
    z, npz = J("rn_z_shape.json"), np.load(os.path.join(HERE, "rn_z_shape.npz"))
    cen = npz["centres"]
    cells = [int(c) for c in npz["cells"]]
    models = (("zh", "c = s = 0", BLUE), ("zk", "wider kernel for the Z ($\\kappa_{g0}$ + 0.10)", ORANGE), ("q", "width through $c_{g0}$ = $-$5.0e-3", GREEN))
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.4), layout="constrained")
    a = ax[0, 0]
    a.axvspan(81, 101, color=BAND, lw=0)
    a.axhline(1.0, color=INK2, lw=0.8)
    for t, lab, col in models:
        x, r, e = ratio(npz, t, [4], 76, 106, cen)
        a.errorbar(x, r, yerr=e if t == "zh" else None, color=col, lw=1.6, marker="o", ms=3.2, label=lab, elinewidth=0.9, capsize=0)
    a.set(xlabel="dimuon mass (GeV)", ylabel="(data $-$ background) / model", ylim=(0.9, 1.1),
          title="(a) Z, pairs with mean |$\\eta$| < 0.6: data over model per 1 GeV bin")
    a.text(81.3, 1.092, "frozen window 81-101", color=INK2, fontsize=8, va="top")
    a.legend(loc="lower center", fontsize=8)
    a.grid(axis="y", color=GRID, lw=0.6)
    a = ax[0, 1]
    w = np.arange(len(cells))
    for k, (t, lab, col) in enumerate(models):
        v = [z["cells"][str(c)][t]["chi2"] for c in cells]
        a.bar(w + (k - 1) * 0.27, v, 0.25, color=col, label=lab)
        for xx, vv in zip(w + (k - 1) * 0.27, v):
            a.text(xx, vv + 8, "%.0f" % vv, ha="center", va="bottom", fontsize=7.5, color=INK2)
    a.axhline(57, color=INK2, lw=0.8, ls=(0, (4, 3)))
    a.text(len(cells) - 0.55, 57, "57 = bins $-$ parameters", color=INK2, fontsize=8, va="bottom", ha="right")
    a.set_xticks(w, ["cell %d" % c for c in cells])
    a.set(ylabel="$\\chi^2$ of the binned fit (60 bins, 3 parameters)", title="(b) Z: adding width worsens the binned spectrum")
    a.grid(axis="y", color=GRID, lw=0.6)
    a = ax[1, 0]
    ws = z["windows_GeV"]
    a.axhline(1.0, color=INK2, lw=0.8)
    for t, lab, col in models:
        r, e = np.array(z["cells"]["4"][t]["R"]), np.array(z["cells"]["4"][t]["eR"])
        a.fill_between(ws, r - e, r + e, color=col, alpha=0.18, lw=0)
        a.plot(ws, r, color=col, lw=1.8, marker="o", ms=3.2, label=lab)
    a.axvline(10, color=INK2, lw=0.8, ls=(0, (4, 3)))
    a.text(10.15, 0.962, "frozen window", color=INK2, fontsize=8)
    a.set(xlabel="half-width w of the window around 91 GeV (GeV)", ylabel="variance of data / variance of model",
          title="(c) Z, mean |$\\eta$| < 0.6: the variance ratio depends on the window")
    a.grid(axis="y", color=GRID, lw=0.6)
    a = ax[1, 1]
    regs = (("81-85", 81, 85), ("85-89", 85, 89), ("89-93", 89, 93), ("93-97", 93, 97), ("97-101", 97, 101))
    a.axhline(1.0, color=INK2, lw=0.8)
    for k, (t, lab, col) in enumerate(models):
        val, err = [], []
        for _, lo, hi in regs:
            mk = (cen > lo) & (cen < hi)
            s = sum(npz["sig_%s_%d" % (t, c)][mk].sum() for c in cells)
            m = sum(npz["model_%s_%d" % (t, c)][mk].sum() for c in cells)
            e2 = 0.0
            for c in cells:
                r, p = (npz["sig_%s_%d" % (t, c)] - npz["model_%s_%d" % (t, c)])[mk], npz["pull_%s_%d" % (t, c)][mk]
                e2 += float(np.sum(np.where(np.abs(p) > 1e-12, r / np.where(np.abs(p) > 1e-12, p, 1.0), 0.0) ** 2))
            val.append(s / m)
            err.append(np.sqrt(e2) / m)
        a.errorbar(np.arange(5) + (k - 1) * 0.18, val, yerr=err, color=col, marker="o", ms=4.5, lw=0, elinewidth=1.2, label=lab)
    a.set_xticks(np.arange(5), ["%s\n%s" % (n, s) for (n, _, _), s in zip(regs, ("low wing", "low shoulder", "peak", "high shoulder", "high wing"))])
    a.set(ylabel="(data $-$ background) / model, five cells", title="(d) Z: narrower core, more in the wings (most at 97-101 GeV)")
    a.grid(axis="y", color=GRID, lw=0.6)
    fig.suptitle("Z peak, data against three models of the width (probe; sandbox numbers)", fontsize=11, fontweight="bold", color=INK)
    out = os.path.join(FIG, "z_core_and_wings.png")
    fig.savefig(out, dpi=170)
    print("wrote", out)


def j_figure():
    if not os.path.exists(os.path.join(HERE, "rn_j_shape.json")):
        print("no J/psi file yet")
        return
    z, npz = J("rn_j_shape.json"), np.load(os.path.join(HERE, "rn_j_shape.npz"))
    cen = npz["centres"]
    cells = [int(c) for c in npz["cells"]]
    th = z["thetas"]
    models = (("n", "narrower kernel ($\\kappa_{g0}$ = %.3f)" % th["n"][1], GREEN), ("zh", "the fit with c = s = 0 ($\\kappa_{g0}$ = %.3f)" % th["zh"][1], BLUE),
              ("w", "wider kernel ($\\kappa_{g0}$ = %.3f)" % th["w"][1], ORANGE))
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.4), layout="constrained")
    for a, group, ttl in ((ax[0, 0], [2, 3, 7, 8], "(a) J/$\\psi$, mean |$\\eta$| < 1.2 (four cells)"), (ax[0, 1], [12, 13, 17, 18], "(b) J/$\\psi$, mean |$\\eta$| $\\geq$ 1.2 (four cells)")):
        a.axvspan(2.95, 3.25, color=BAND, lw=0)
        a.axhline(1.0, color=INK2, lw=0.8)
        for t, lab, col in models:
            x, r, e = ratio(npz, t, group, 2.90, 3.30, cen)
            a.errorbar(x, r, yerr=e if t == "zh" else None, color=col, lw=1.5, marker="o", ms=2.8, label=lab, elinewidth=0.8, capsize=0)
        a.set(xlabel="dimuon mass (GeV)", ylabel="(data $-$ background) / model", ylim=(0.8, 1.2), title=ttl + ": data / model, 10 MeV bins")
        a.grid(axis="y", color=GRID, lw=0.6)
    ax[0, 0].legend(loc="upper center", fontsize=8)
    a = ax[1, 0]
    w = np.arange(len(cells))
    for k, (t, lab, col) in enumerate(models):
        v = [z["cells"][str(c)][t]["chi2"] for c in cells]
        a.bar(w + (k - 1) * 0.27, v, 0.25, color=col, label=lab)
    a.axhline(77, color=INK2, lw=0.8, ls=(0, (4, 3)))
    a.text(len(cells) - 0.55, 77, "77 = bins $-$ parameters", color=INK2, fontsize=8, va="bottom", ha="right")
    a.set_xticks(w, ["cell %d" % c for c in cells])
    a.set(ylabel="$\\chi^2$ of the binned fit (80 bins, 3 parameters)", title="(c) J/$\\psi$: binned $\\chi^2$ per cell")
    a.set_yscale("log")
    a.grid(axis="y", color=GRID, lw=0.6)
    a.legend(fontsize=8, loc="upper right")
    a = ax[1, 1]
    ws = np.array(z["windows_GeV"]) * 1e3
    a.axhline(1.0, color=INK2, lw=0.8)
    for c, ls in ((2, "-"), (3, (0, (4, 2))), (7, (0, (1, 1.5))), (8, (0, (5, 1, 1, 1)))):
        r, e = np.array(z["cells"][str(c)]["zh"]["R"]), np.array(z["cells"][str(c)]["zh"]["eR"])
        a.errorbar(ws, r, yerr=e, color=BLUE, lw=1.6, ls=ls, marker="o", ms=3.2, elinewidth=0.9, label="cell %d" % c)
    a.axvline(150, color=INK2, lw=0.8, ls=(0, (4, 3)))
    a.set(xlabel="half-width w of the window around 3.10 GeV (MeV)", ylabel="variance of data / variance of model",
          title="(d) J/$\\psi$, the fit with c = s = 0: variance ratio against the window")
    a.grid(axis="y", color=GRID, lw=0.6)
    a.legend(fontsize=8, ncols=2)
    fig.suptitle("J/$\\psi$ peak under the rule, data against three kernels (probe; sandbox numbers)", fontsize=11, fontweight="bold", color=INK)
    out = os.path.join(FIG, "jpsi_core_and_wings.png")
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "z"):
        z_figure()
    if what in ("all", "j"):
        j_figure()

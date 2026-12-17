"""Figures for the background layer. ASCII only."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ARR = np.load(os.path.join(HERE, "bg_fitlayer_arrays.npz"))
F = json.load(open(os.path.join(HERE, "bg_fitlayer.json")))
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "figures", "2026-11-29_background_layer"))
MRES = {"Z": 91.1876, "J": 3.0969}
HALF = {"Z": 30.0, "J": 0.475}
CELLS = {"Z": [4, 8, 9, 13, 14, 19], "J": [2, 3, 7, 8, 12, 13, 17, 18]}
NAME = {"Z": "Z -> mu mu", "J": "J/psi -> mu mu"}
C_DATA, C_MODEL, C_BKG, C_TOT = "#1f2937", "#2563eb", "#f59e0b", "#111827"


def cell_arrays(res, cell):
    g = lambda k: np.asarray(ARR["%s_%d_%s" % (res, cell, k)], float)
    return dict(xc=g("xc"), dc=g("dc"), fc=g("fc"), sc=g("sc"),
                xw=g("xw"), dw=g("dw"), fw=g("fw"), sw=g("sw"),
                ck=g("cov_k_cond"))


def panel(ax, axr, res, cell):
    a = cell_arrays(res, cell)
    fit = F[res][str(cell)]["fit"]
    N_m, N_c, k0, k1 = fit["N_m"], fit["N_c"], fit["k0"], fit["k1"]
    m0, h = MRES[res], HALF[res]
    mc = m0 + a["xc"] * h
    mw = m0 + a["xw"] * h
    pc_m = a["fc"] * N_c
    pc_b = (k0 + k1 * a["xc"]) * a["sc"]
    pw_m = a["fw"] * N_m
    pw_b = (k0 + k1 * a["xw"]) * a["sw"]
    ax.axvspan(mw.min() - 0.5 * (mw[1] - mw[0]), mw.max() + 0.5 * (mw[1] - mw[0]),
               color="#94a3b8", alpha=0.13, lw=0)
    ax.errorbar(mc, a["dc"], yerr=np.sqrt(np.clip(a["dc"], 1, None)), fmt="o", ms=2.6,
                color=C_DATA, mfc="white", mew=0.8, lw=0.0, capsize=0, label="data, control bands")
    ax.errorbar(mw, a["dw"], yerr=np.sqrt(np.clip(a["dw"], 1, None)), fmt="o", ms=3.0,
                color=C_DATA, mew=0.9, lw=0.0, capsize=0, label="data, window")
    ax.plot(mc, pc_m, ls="--", lw=1.4, color=C_MODEL, label="model tail")
    pos_c, pos_w = pc_b > 0, pw_b > 0
    ax.plot(mc[pos_c], pc_b[pos_c], ls=":", lw=1.4, color=C_BKG, label="background k(m) x same-sign")
    if pos_w.any():
        ax.plot(mw[pos_w], pw_b[pos_w], ls=":", lw=1.4, color=C_BKG)
    ax.plot(mw, pw_m, ls="--", lw=1.4, color=C_MODEL)
    pass
    ax.plot(mc, pc_m + pc_b, lw=0.9, color=C_TOT, alpha=0.85)
    ax.plot(mw, pw_m + pw_b, lw=0.9, color=C_TOT, alpha=0.85)
    ax.set_yscale("log")
    ax.set_xlim(mc.min() - 0.6 * h, mc.max() + 0.6 * h)
    ax.tick_params(labelsize=7, length=2.5)
    ax.set_title("%s cell %d   k0 = %.2f, k1 = %+.2f\nB/win = %.2f%%, chi2/ndf = %.2f"
                 % (res, cell, k0, k1, 100 * fit["B_over_window"], fit["chi2_ndf"]),
                 fontsize=7.4, pad=3)
    pull = np.concatenate([(a["dc"] - (pc_m + pc_b)) / np.sqrt(np.clip(a["dc"], 1, None)),
                           (a["dw"] - (pw_m + pw_b)) / np.sqrt(np.clip(a["dw"], 1, None))])
    axr.axhline(0, color="#9ca3af", lw=0.7)
    axr.axhspan(-2, 2, color="#e5e7eb", alpha=0.6, lw=0)
    axr.plot(np.concatenate([mc, mw]), pull, "o", ms=2.0, color=C_DATA)
    axr.set_ylim(-5, 5)
    axr.set_xlim(ax.get_xlim())
    axr.tick_params(labelsize=6, length=2)
    axr.set_xlabel("m [GeV]", fontsize=7)
    axr.set_ylabel("pull", fontsize=6)


def make(res, nrow, ncol):
    cells = CELLS[res]
    fig = plt.figure(figsize=(4.2 * ncol, 2.9 * nrow + 0.4))
    gs = fig.add_gridspec(nrow, ncol, hspace=0.42, wspace=0.22)
    for i, cell in enumerate(cells):
        r, c = divmod(i, ncol)
        inner = gs[r, c].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.06)
        ax, axr = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        panel(ax, axr, res, cell)
        if i == 0:
            ax.legend(fontsize=6.2, loc="lower left", frameon=False, ncols=2)
        if r < nrow - 1:
            ax.set_xticklabels([])
    fig.suptitle("%s: control bands and window, fitted with the same-sign template" % NAME[res], fontsize=10)
    fig.savefig(os.path.join(OUT, "layer_%s.png" % res), dpi=170, bbox_inches="tight")
    plt.close(fig)


def summary():
    fig, axs = plt.subplots(1, 3, figsize=(11.2, 3.2))
    labels, k0s, k1s, fr = [], [], [], []
    for res in ("Z", "J"):
        for cell in CELLS[res]:
            fit = F[res][str(cell)]["fit"]
            ck = cell_arrays(res, cell)["ck"]
            sd0, sd1 = np.sqrt(np.clip(np.diag(ck), 0, None))
            labels.append("%s %d" % (res, cell))
            k0s.append((fit["k0"], sd0))
            k1s.append((fit["k1"], sd1))
            fr.append(100 * fit["B_over_window"])
    x = np.arange(len(labels))
    zend = len(CELLS["Z"])
    for ax, vals, lab in ((axs[0], k0s, "k0"), (axs[1], k1s, "k1")):
        y = np.array([v[0] for v in vals]); e = np.array([v[1] for v in vals])
        ax.errorbar(x[:zend], y[:zend], yerr=e[:zend], fmt="o", ms=4.5, color="#2563eb",
                    capsize=2, lw=0, elinewidth=1, label="Z")
        ax.errorbar(x[zend:], y[zend:], yerr=e[zend:], fmt="s", ms=4.5, color="#dc2626",
                    capsize=2, lw=0, elinewidth=1, label="J/psi")
        ax.axhline(0, color="#9ca3af", lw=0.8)
        ax.set_ylabel(lab, fontsize=9)
        ax.legend(fontsize=7.5, frameon=False)
        ax.tick_params(labelsize=7.5)
        ax.set_ylim(-3.6, 10.5)
    axs[2].bar(x[:zend], fr[:zend], color="#2563eb", label="Z")
    axs[2].bar(x[zend:], fr[zend:], color="#dc2626", label="J/psi")
    axs[2].set_yscale("symlog", linthresh=1.0)
    axs[2].set_ylabel("background / window [%]", fontsize=9)
    axs[2].legend(fontsize=7.5, frameon=False)
    axs[2].tick_params(labelsize=7.5)
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, fontsize=7)
        ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    fig.suptitle("Same-sign template coefficients and the background fraction per cell", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "layer_k.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    make("Z", 3, 2)
    make("J", 2, 4)
    summary()
    print("wrote", sorted(os.listdir(OUT)))

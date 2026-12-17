"""Figure for the J/psi window-mean misfit: the residual pattern and the data's flat core."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")

def main():
    km = json.load(open(os.path.join(HERE, "kmean.json"), encoding="utf-8"))
    kc = json.load(open(os.path.join(HERE, "kcore.json"), encoding="utf-8"))
    k2 = json.load(open(os.path.join(HERE, "kmean2.json"), encoding="utf-8"))
    cells = [2, 3, 7, 8, 12, 13, 17, 18]
    ipt = [(c - 1) % 5 + 1 for c in cells]
    r = np.array([km["cells"][str(c)]["residual_MeV"] for c in cells])
    sd = np.array([km["cells"][str(c)]["sd_mean"] for c in cells]) * 1e3
    wide = np.array([kc["cells"][cells.index(c)]["wide_mean"] for c in cells])
    core = np.array([kc["cells"][cells.index(c)]["core40"]["mean_bg_sub"] for c in cells])
    model = np.array([km["cells"][str(c)]["m_model_signal"] for c in cells])
    kc2 = json.load(open(os.path.join(HERE, "kcore2.json"), encoding="utf-8"))
    mcore = np.array([kc2["cells"][str(c)]["model_core"] for c in cells])
    fig, ax = plt.subplots(1, 2, figsize=(15.5, 5.6))
    x = np.arange(len(cells))
    cols = ["#3B82F6" if v == 2 else "#EF4444" for v in ipt]
    ax[0].axhline(0.0, color="#6B7280", lw=1.0)
    ax[0].errorbar(x, r, yerr=sd, fmt="none", ecolor="#374151", capsize=3, lw=1.2)
    ax[0].bar(x, r, color=cols, width=0.62, zorder=3)
    for i, v in enumerate(r):
        ax[0].text(x[i], v + (0.16 if v > 0 else -0.34), "%+.2f" % v, ha="center", fontsize=9)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(["%d\n(ipt %d)" % (c, i2) for c, i2 in zip(cells, ipt)], fontsize=9)
    ax[0].set_ylabel("data minus prediction, window mean (MeV)")
    ax[0].set_title("(a) the mean row is off in every cell, alternating with the pT bin", fontsize=11)
    ax[0].set_ylim(-3.1, 1.8)
    ax[0].grid(True, axis="y", alpha=0.25)
    h = [plt.Rectangle((0, 0), 1, 1, color="#3B82F6"), plt.Rectangle((0, 0), 1, 1, color="#EF4444")]
    ax[0].legend(h, ["ipt 2 (pair pT 8-15 GeV)", "ipt 3 (pair pT 15-40 GeV)"], fontsize=9, loc="lower left")
    ax[1].plot(x, 1e3 * (wide - 3.0969), "o-", color="#3B82F6", label="data, wide window 2.95-3.25")
    ax[1].plot(x, 1e3 * (core - 3.0969), "s-", color="#111827", label="data, core |m - m_Jpsi| < 40 MeV")
    ax[1].plot(x, 1e3 * (model - 3.0969), "^--", color="#F59E0B", label="model, wide window")
    ax[1].plot(x, 1e3 * (mcore - 3.0969), "v--", color="#10B981", label="model, core |m - m_Jpsi| < 40 MeV")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(["%d\n(ipt %d)" % (c, i2) for c, i2 in zip(cells, ipt)], fontsize=9)
    ax[1].set_ylabel("mean mass minus 3.0969 GeV (MeV)")
    ax[1].set_title("(b) the data's peak is flat in pT; the wide-window mean is not", fontsize=11)
    ax[1].grid(True, alpha=0.25)
    ax[1].legend(fontsize=9, loc="lower right")
    sw = kc["splits"]["wide_ipt3_minus_ipt2_MeV"]
    sc = kc["splits"]["core40_ipt3_minus_ipt2_MeV"]
    sm = 1e3 * (model[np.array(ipt) == 3].mean() - model[np.array(ipt) == 2].mean())
    ax[1].set_ylim(-8.8, 4.6)
    smc = kc2["splits"]["model_core_ipt3_minus_ipt2_MeV"]
    ax[1].text(0.02, 0.98, "ipt 3 minus ipt 2:  data wide %+.2f,  data core %+.2f,  model wide %+.2f,  model core %+.2f MeV"
               % (sw, sc, sm, smc), transform=ax[1].transAxes, fontsize=9, va="top")
    fig.suptitle("The J/psi window-mean misfit follows the pT dependence of the model's low-mass tail", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, "window_mean_misfit.png")
    fig.savefig(p, dpi=150)
    print("wrote", p)
    print("best shape", k2["best"], "P", k2["predictions"])

if __name__ == "__main__":
    main()
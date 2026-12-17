import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
ex = json.load(open(os.path.join(H, "jtc_extras.json")))
st = json.load(open(os.path.join(H, "../2026-11-29_fit_library/kstage.json")))["J"]["cells"]
ka = json.load(open(os.path.join(H, "ka2kb.json")))
cells = [str(c) for c in (2, 3, 7, 8, 12, 13, 17, 18)]; x = np.arange(8)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].bar(x, [ex["adopted_vs_new"][c]["dmean_MeV"] for c in cells], 0.6, label="new table - adopted (theta = 0)")
ax[0].errorbar(x, [ex["adopted_vs_new"][c]["gen_cut_same_pool_dmean_MeV"] for c in cells], fmt="k_", capsize=4, label="same pool, cut on generator pT - adopted")
ax[0].errorbar(x + 0.2, np.zeros(8), yerr=[ex["cells"][c]["err_mean_MeV"] for c in cells], fmt="r.", capsize=3, label="model sampling error")
ax[0].axhline(2.67, color="r", ls="--", lw=1); ax[0].set_ylabel("window mean (MeV)"); ax[0].legend(fontsize=7)
ax[1].bar(x, [ex["adopted_vs_new"][c]["dvar_pct"] for c in cells], 0.6)
ax[1].errorbar(x, [ex["adopted_vs_new"][c]["gen_cut_same_pool_dvar_pct"] for c in cells], fmt="k_", capsize=4)
ax[1].errorbar(x + 0.2, np.zeros(8), yerr=[ex["cells"][c]["err_var_pct"] for c in cells], fmt="r.", capsize=3)
ax[1].set_ylabel("window variance (%)")
for a in ax[:2]:
    a.set_xticks(x); a.set_xticklabels(cells); a.set_xlabel("J/psi cell")
pri = {"kappa_g0": 0.15, "kappa_g1": 0.15}
ch = [r for r in ex["derivative_changes"] if r["row"] == "mean" and r["param"] in pri]
for k, (p, col) in enumerate((("kappa_g0", "#1f77b4"), ("kappa_g1", "#ff7f0e"))):
    adopted = [next(r for r in ch if r["param"] == p and r["cell"] == int(c))["adopted"] * 0.15 / st[c]["sd_mean"] for c in cells]
    new = [next(r for r in ch if r["param"] == p and r["cell"] == int(c))["new"] * 0.15 / st[c]["sd_mean"] for c in cells]
    ax[2].plot(x, adopted, "o--", color=col, mfc="none", label=p + " adopted"); ax[2].plot(x, new, "s-", color=col, label=p + " cut after kernel")
ax[2].set_xticks(x); ax[2].set_xticklabels(cells); ax[2].set_xlabel("J/psi cell"); ax[2].set_ylabel("d(mean)/d(kappa) x prior / data error"); ax[2].legend(fontsize=7)
fig.suptitle("J/psi model table, steps on the corrected pT after the kernel (probe level, sandbox seed 20261204; 250 JPG2 files, W1)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(H, "../../figures/2026-12-03_jpsi_table_cut_after_kernel/table_cut_after_kernel.png"), dpi=130)

import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
ex = json.load(open(os.path.join(H, "zt_extras.json")))
cells = list(ex["comparison"].keys()); x = np.arange(len(cells))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k, (key, lab, col) in enumerate((("iii_minus_i", "A x T x U (generator-level) - unweighted", "#1f77b4"), ("A_only_minus_i", "A only - unweighted", "#2ca02c"), ("v_minus_ii", "T, U on post-kernel quantities - nominal (diagnostic)", "#ff7f0e"))):
    ax[0].bar(x + (k - 1) * 0.27, [ex["comparison"][c][key]["dmean_MeV"] for c in cells], 0.27, label=lab, color=col)
    ax[1].bar(x + (k - 1) * 0.27, [ex["comparison"][c][key]["dvar_pct"] for c in cells], 0.27, color=col)
ax[0].errorbar(x, np.zeros(len(x)), yerr=[ex["cells"][c]["data_err_mean_MeV"] if ex["cells"][c]["data_err_mean_MeV"] == ex["cells"][c]["data_err_mean_MeV"] else 0 for c in cells], fmt="k_", capsize=4, label="data stat. error")
ax[0].errorbar(x + 0.35, np.zeros(len(x)), yerr=[ex["cells"][c]["err_mean_MeV"] for c in cells], fmt="r.", capsize=3, label="model sampling error")
ax[1].errorbar(x, np.zeros(len(x)), yerr=[ex["cells"][c]["data_err_var_pct"] if ex["cells"][c]["data_err_var_pct"] == ex["cells"][c]["data_err_var_pct"] else 0 for c in cells], fmt="k_", capsize=4)
ax[1].errorbar(x + 0.35, np.zeros(len(x)), yerr=[ex["cells"][c]["err_var_pct"] for c in cells], fmt="r.", capsize=3)
for a, yl in zip(ax, ("window mean (MeV)", "window variance (%)")):
    a.set_xticks(x); a.set_xticklabels(cells); a.set_xlabel("Z cell"); a.set_ylabel(yl)
ax[0].legend(fontsize=7)
fig.suptitle("Z model at theta = 0, ZTG1-r (12.0M pairs, same kernel draws; probe level, adopted seed protocol). Cell 19 has no data error (B<0).", fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(H, "../../figures/2026-12-03_z_table_weighted/z_weight_effect.png"), dpi=130)

import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(H, "jsa_analysis.json")))
F = json.load(open(os.path.join(H, "jsa_fit.json")))
cells = list(A["cells"].keys()); x = np.arange(len(cells))
fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
def bars(a, key, err, ylabel, title, floor=None):
    for k, (w, col) in enumerate((("W1", "#1f77b4"), ("W2", "#ff7f0e"))):
        a.bar(x + (k - 0.5) * 0.36, [A["cells"][c][w][key] for c in cells], 0.36, color=col, label=w)
    a.errorbar(x, np.zeros(len(x)), yerr=[A["cells"][c][err] for c in cells], fmt="k_", capsize=4, label="data stat. error (1 sigma)")
    if floor: a.axhline(floor, color="r", ls="--", lw=1, label="mean floor 2.67 MeV")
    a.set_xticks(x); a.set_xticklabels(cells); a.set_xlabel("J/psi cell"); a.set_ylabel(ylabel); a.set_title(title, fontsize=9)
bars(ax[0], "dmean_MeV", "stat_mean_MeV", "kernel cut - generator cut (MeV)", "window mean mass", 2.67); ax[0].legend(fontsize=7)
bars(ax[1], "dvar_pct", "stat_var_pct", "difference (%)", "window variance")
bars(ax[2], "dfw_pct", "stat_count_pct", "difference (%)", "window share fw (error: 1/sqrt(data count))")
names = F["names"]; w = 0.36
for k, (t, col) in enumerate((("mean_var_W1", "#1f77b4"), ("mean_var_W2", "#ff7f0e"))):
    ax[3].bar(np.arange(12) + (k - 0.5) * w, F["rows"][t]["entry_stat"], w, color=col, label=t[-2:])
ax[3].set_xticks(range(12)); ax[3].set_xticklabels(names, rotation=70, fontsize=7); ax[3].set_ylabel("shift / statistical error")
ax[3].set_title("J/psi refit with the offsets (mean, variance)", fontsize=9); ax[3].axhline(0, color="k", lw=0.5)
fig.suptitle("J/psi model at theta = 0: trigger steps on the smeared muon pT minus on the generator-level pT "
             "(probe level, sandbox seed; same rows and draws; 250 JPG2 files; W1 = T1 clamped to the edge bin, W2 = T1 = 1 below the steps)", fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.94))
os.makedirs("../../figures/2026-12-03_jpsi_step_after_kernel", exist_ok=True)
fig.savefig("../../figures/2026-12-03_jpsi_step_after_kernel/step_after_kernel.png", dpi=130)

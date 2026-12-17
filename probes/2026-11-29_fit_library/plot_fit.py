"""The 12-parameter data fit: parameters, window means, chi2 blocks, closure widths (2026-11-29)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
os.makedirs(FIG, exist_ok=True)

NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
Z = json.load(open(os.path.join(HERE, "data_fit_Z.json")))
J = json.load(open(os.path.join(HERE, "data_fit_J.json")))
BZ = json.load(open(os.path.join(HERE, "data_fit_blocks_Z.json")))
BJ = json.load(open(os.path.join(HERE, "data_fit_blocks_J.json")))
CG = json.load(open(os.path.join(HERE, "closure_gauss_Z.json")))

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.26)

# (a) the twelve parameters, in units of their prior width
ax = fig.add_subplot(gs[0, 0])
y = np.arange(12)[::-1]
for off, d, mk, lab in ((0.16, Z, "o", "Z"), (-0.16, J, "s", "J/psi")):
    p = np.array(d["par"][:12]) / np.array(d["prior"])
    s = np.array(d["sigma_sol"][:12]) / np.array(d["prior"])
    col = "C0" if lab == "Z" else "C1"
    ax.errorbar(p, y + off, xerr=s, fmt=mk, color=col, ms=5, lw=1.2, capsize=0, label=lab)
ax.axvline(0, color="0.6", lw=0.8)
ax.axvspan(-1, 1, color="0.9", zorder=0)
ax.set_yticks(y)
ax.set_yticklabels(NAMES, fontsize=9)
ax.set_xlabel("value in units of the prior width")
ax.set_title("(a) the twelve parameters, data (one sigma from the frozen whitening)")
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.3, axis="x")

# (b) window mean pulls per cell
ax = fig.add_subplot(gs[0, 1])
for i, (b, lab, col) in enumerate(((BZ, "Z", "C0"), (BJ, "J/psi", "C1"))):
    cells = sorted(int(c) for c in b["cells"])
    pw = [b["cells"][str(c)]["pulls"] for c in cells]
    ax.plot(cells, [p[1] for p in pw], "o-", color=col, label=lab + " mean")
    ax.plot(cells, [p[2] for p in pw], "s--", color=col, alpha=0.55, label=lab + " var")
ax.axhline(0, color="0.5", lw=0.8)
ax.axhspan(-1, 1, color="0.9", zorder=0)
ax.axhspan(-2, 2, color="0.94", zorder=0)
ax.set_xlabel("cell")
ax.set_ylabel("pull of the window moment at the solution")
ax.set_title("(b) where the J/psi window block fails: the mean row")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)

# (c) chi2 per row, by block
ax = fig.add_subplot(gs[1, 0])
blocks = ["ctrl", "win", "prior", "theta"]
ncols = {"ctrl": 40 * 5 if False else 150, "win": 20, "prior": 5.0, "theta": 12.0}
xs = np.arange(len(blocks))
for i, (b, lab, col) in enumerate(((BZ, "Z (ndf %d)" % BZ["ndf"], "C0"),
                                   (BJ, "J/psi (ndf %d)" % BJ["ndf"], "C1"))):
    rows = {"ctrl": 0, "win": 0, "prior": 0, "theta": 0}
    for c in b["cells"].values():
        rows["ctrl"] += c["ctrl"]
        rows["win"] += c["win"]
        rows["prior"] += c["prior"]
    rows["theta"] = b["totals"]["theta"]
    nrow = {"ctrl": sum(c["nctrl"] for c in b["cells"].values()), "win": 4 * len(b["cells"]),
            "prior": len(b["cells"]), "theta": 12}
    val = [rows[k] / nrow[k] for k in blocks]
    ax.bar(xs + (i - 0.5) * 0.36, val, width=0.36, color=col, label=lab)
ax.axhline(1, color="k", lw=0.8, ls="--")
ax.set_xticks(xs)
ax.set_xticklabels(["control\nbands", "window\nfour numbers", "tail\nprior", "parameter\npriors"])
ax.set_ylabel("chi2 per row")
ax.set_title("(c) chi2 per row: the control bands are the same in both; the window block is not")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

# (d) closure pull widths
ax = fig.add_subplot(gs[1, 1])
th = np.array([t["theta"] for t in CG["toys"]])
sg = np.array([t["sigma"] for t in CG["toys"]])
w = th.std(axis=0) / sg.mean(axis=0) * 0 + th.std(axis=0) / np.median(sg, axis=0)
y = np.arange(12)[::-1]
ax.barh(y, w, color=["C3" if w[i] < 0.6 else "C0" for i in range(12)])
ax.axvline(1, color="k", lw=0.8, ls="--")
ax.set_yticks(y)
ax.set_yticklabels(NAMES, fontsize=9)
ax.set_xlabel("scatter of the toy estimates / quoted sigma")
ax.set_title("(d) the quoted errors are %s" % ("conservative by up to a factor two"))
ax.grid(alpha=0.3, axis="x")

fig.suptitle("The twelve-parameter fit on data: Z closes, J/psi does not, and the toy pulls are narrow", fontsize=13)
out = os.path.join(FIG, "data_fit.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print("wrote", out)

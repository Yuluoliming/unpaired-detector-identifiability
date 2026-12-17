# -*- coding: utf-8 -*-
"""Figure of the joint fit with the phi rows: residuals against phi and chi2 per row by block (probe).
usage: python -B plot_pr.py  -> figures/2026-12-04_phi_rows_in_the_joint_fit/phi_rows_in_the_fit.{png,pdf}
2026-12-17: restyled after the HSF / mplhep CMS conventions (otus_analysis.plot); the rows, the residuals and the
chi2 per block are those of the 2026-12-04 script (kept in paper/preread/figures_before_hep_style/batch2/).  The
suptitle (chi2 3718 for 1277 rows, 64 parameters; probe, sandbox numbers), which the thesis trimmed off, is no longer
drawn: the header is "CMS Open Data, 2012 (8 TeV)" and those numbers stay in pr_like_fit.json and the NOTE.  The
J/psi cells are coloured in pairs (2, 3), (7, 8), (12, 13), (17, 18): solid the first, dashed the second.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from otus_analysis import plot as hp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-04_phi_rows_in_the_joint_fit")
os.makedirs(OUT, exist_ok=True)
F = json.load(open(os.path.join(HERE, "pr_like_fit.json"), encoding="utf-8"))
R = np.load(os.path.join(HERE, "pr_like_fit.npz"))["rows"]
COL = {0: hp.BLUE, 1: hp.ORANGE, 2: hp.RED, 3: hp.PURPLE}
CELL_COL = (hp.P10[0], hp.P10[1], hp.P10[4], hp.P10[5])
PHI = -180.0 + 30.0 * (np.arange(12) + 0.5)
XLAB = r"$\phi$ of the positive muon [deg]"

hp.use_style()
fig, ax = plt.subplots(2, 2, figsize=(10.0, 6.25), layout="constrained")
hp.reserve_header(fig)
z, j = R[R[:, 0] == 0], R[R[:, 0] == 1]
a = ax[0, 0]
for cell in np.unique(z[:, 1]):
    for cls in np.unique(z[z[:, 1] == cell][:, 3]):
        s = z[(z[:, 1] == cell) & (z[:, 3] == cls)]
        s = s[np.argsort(s[:, 2])]
        a.plot(PHI[s[:, 2].astype(int)], 1e3 * (s[:, 5] - s[:, 8]), color=COL[int(cls)], lw=1.3, alpha=0.9)
for cls, lab in ((0, r"0: both $|\eta| < 1.2$"), (1, r"1: $\mu^{+}$ barrel, $\mu^{-}$ endcap"),
                 (2, r"2: $\mu^{+}$ endcap, $\mu^{-}$ barrel"), (3, r"3: both $|\eta| \geq 1.2$")):
    a.plot([], [], color=COL[cls], lw=2, label=lab)
a.axhline(0, color=hp.REF, lw=0.9, ls="--")
a.set_title(r"(a) $Z$: window mean mass, one line per (cell, class)")
a.set_xlabel(XLAB)
a.set_ylabel("Data $-$ model [MeV]")
a.set_ylim(-700, 340)
a.legend(loc="lower center", ncol=2, fontsize=9.0, columnspacing=0.9, handlelength=1.2, handletextpad=0.4,
         title="Class", title_fontsize=9.0)
for a, col, unit, scale, name, ylim in ((ax[0, 1], 5, "Data $-$ model [MeV]", 1e3, "window mean mass", (-4.9, 1.9)),
                                        (ax[1, 0], 7, r"Data $-$ model [$10^{-4}$ GeV$^{-1}$]", 1e4, "charge statistic $Q$",
                                         (-42.0, 22.0))):
    for i, cell in enumerate(np.unique(j[:, 1])):
        s = j[j[:, 1] == cell]
        s = s[np.argsort(s[:, 2])]
        a.plot(PHI[s[:, 2].astype(int)], scale * (s[:, col] - s[:, col + 3]), color=CELL_COL[i // 2],
               ls=("-", "--")[i % 2], lw=1.4, label="Cell %d" % cell)
    a.axhline(0, color=hp.REF, lw=0.9, ls="--")
    a.set_title(r"(%s) $J/\psi$: %s, one line per cell" % ("b" if col == 5 else "c", name))
    a.set_xlabel(XLAB)
    a.set_ylabel(unit)
    a.set_ylim(*ylim)
    a.legend(loc="lower center", ncol=4, fontsize=9.0, columnspacing=1.0, handlelength=2.0)
for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
    a.set_xlim(-180, 180)
    a.set_xticks(np.arange(-180, 181, 60))
a = ax[1, 1]
keys = [k for k in F["blocks"] if "control" not in k and "count" not in k and "window" not in k]
val = [F["blocks"][k][0] / F["blocks"][k][1] for k in keys]
a.barh(range(len(keys)), val, color=[hp.BLUE if k.startswith("Z") else hp.ORANGE for k in keys], height=0.6)
for i, k in enumerate(keys):
    a.text(val[i], i, "  %.0f / %d rows" % tuple(F["blocks"][k]), va="center", fontsize=9.0)
a.set_yticks(range(len(keys)))
a.set_yticklabels([(r"$J/\psi$" + k[1:]) if k.startswith("J ") else (r"$Z$" + k[1:]) for k in keys], fontsize=9.5)
hp.categorical(a, "y")
a.tick_params(axis="y", which="major", length=0)
a.invert_yaxis()
a.axvline(1.0, color=hp.REF, lw=0.9, ls="--")
a.set_xscale("log")
a.set_xlim(0.8, 80.0)
a.set_xlabel(r"$\chi^{2}$ per row (each block alone, own covariance)")
a.set_title("(d) Which rows the twelve-parameter family describes")
hp.headers(fig, [(list(ax.ravel()), "data")])
hp.save(fig, os.path.join(OUT, "phi_rows_in_the_fit.pdf"), os.path.join(OUT, "phi_rows_in_the_fit.png"))
print(os.path.join(OUT, "phi_rows_in_the_fit.png"))

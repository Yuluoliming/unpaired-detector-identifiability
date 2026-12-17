# -*- coding: utf-8 -*-
"""Figure for the psi(2S) gun probe: the mass spectrum the gun makes and the yield per cell.

Reads probes/2026-11-29_psi2s_gun/probe.json (written by probe.py) and the binary lo.bin, writes
figures/2026-11-29_psi2s_gun/gun_probe.png.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_psi2s_gun")
WIN = (3.5661, 3.8061)
POLE = 3.68610
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")


def main():
    os.makedirs(FIG, exist_ok=True)
    rep = json.load(open(os.path.join(HERE, "probe.json"), encoding="utf-8"))["files"]
    a = np.fromfile(os.path.join(HERE, "lo.bin"), dtype=np.float32).reshape(-1, 16).astype(np.float64)
    m = a[:, 0]
    fig, ax = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    edges = np.linspace(3.10, 3.90, 321)
    ax[0].hist(m, bins=edges, histtype="step", lw=1.4, color="#2b6cb0")
    ax[0].set_yscale("log")
    for x in WIN:
        ax[0].axvline(x, color="#c53030", ls="--", lw=1.2)
    ax[0].axvline(POLE, color="#2f855a", ls="-.", lw=1.2)
    ax[0].set_xlabel("reconstructed dimuon mass [GeV]")
    ax[0].set_ylabel("pairs per 1 MeV (log)")
    ax[0].set_title("(a) the gun's mass spectrum: the pole, the FSR tail, the window")
    ax[0].text(POLE + 0.005, ax[0].get_ylim()[1] * 0.25, "PDG pole 3.68610", color="#2f855a", fontsize=9)
    ax[0].text(WIN[0] - 0.115, ax[0].get_ylim()[1] * 0.25, "window", color="#c53030", fontsize=9)
    ax[0].grid(alpha=0.25)

    lo_key = [k for k in rep if k.startswith("lo")][0]
    hi_key = [k for k in rep if k.startswith("hi")][0]
    cells = [int(c) for c in rep[lo_key]["per_cell_window"].keys()]
    labels = []
    for c in cells:
        ieta, ipt = divmod(c, 5)
        labels.append("e%d_p%d" % (ieta, ipt))
    lo = np.array([rep[lo_key]["per_cell_window"][str(c)] for c in cells], dtype=float) / 1e5
    hi = np.array([rep[hi_key]["per_cell_window"][str(c)] for c in cells], dtype=float) / 1e5
    x = np.arange(len(cells))
    ax[1].bar(x - 0.2, lo, width=0.4, color="#2b6cb0", label="lo part, pT from 9 GeV")
    ax[1].bar(x + 0.2, hi, width=0.4, color="#dd6b20", label="hi part, pT from 20 GeV")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(labels, rotation=45, fontsize=9)
    ax[1].set_ylabel("pairs in the window per 100,000 events")
    ax[1].set_title("(b) where the pairs land: the twelve onia cells")
    ax[1].legend(fontsize=9, frameon=False)
    ax[1].grid(alpha=0.25, axis="y")
    fig.suptitle("psi(2S) particle gun: the JPG2 recipe with the inserted onium changed to 100443", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(FIG, "gun_probe.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

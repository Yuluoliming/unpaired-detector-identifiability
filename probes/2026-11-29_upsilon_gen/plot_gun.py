# -*- coding: utf-8 -*-
"""Figure for the Upsilon(1S) particle-gun sample (2026-11-29)."""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
FOLDER = r"D:\otus_program_data\UPS1S"
FIG = os.path.join(ROOT, "figures", "2026-11-29_upsilon_gen")
COLS = 16


def main():
    d = json.load(open(os.path.join(HERE, "upsilon_sample.json"), encoding="utf-8"))
    paths = sorted(glob.glob(os.path.join(FOLDER, "hi_*.bin")))[:6] + sorted(glob.glob(os.path.join(FOLDER, "lo_*.bin")))[:4]
    m = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, COLS)[:, 0] for p in paths])
    edges = np.arange(9.0, 9.801, 0.001)
    h, _ = np.histogram(m, bins=edges)
    os.makedirs(FIG, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(14.6, 4.4), gridspec_kw=dict(left=0.075, right=0.985, wspace=0.22))
    ax[0].stairs(h, edges, color="#3B82F6")
    ax[0].axvline(9.4603, color="#10B981", lw=1.4)
    ax[0].axvline(9.2103, color="#94A3B8", ls="--", lw=1.1)
    ax[0].axvline(9.7103, color="#94A3B8", ls="--", lw=1.1)
    ax[0].text(9.463, h.max() * 0.55, "PDG pole 9.4603", color="#10B981", fontsize=9)
    ax[0].text(9.20, h.max() * 0.9, "window 9.2103-9.7103", color="#475569", fontsize=9)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("reconstructed dimuon mass [GeV]")
    ax[0].set_ylabel("rows per 1 MeV (10 files)")
    ax[0].set_title("(a) the mass peak sits at the pole, the FSR tail reaches 9.2 GeV")
    cells = [int(c) for c in d["per_cell_window"]]
    allv = [d["per_cell_window"][str(c)] / 1e6 for c in cells]
    stepv = [d["per_cell_window_steps"][str(c)] / 1e6 for c in cells]
    x = np.arange(len(cells))
    ax[1].bar(x - 0.2, allv, width=0.4, color="#94A3B8", label="in the window, all pairs")
    ax[1].bar(x + 0.2, stepv, width=0.4, color="#F59E0B", label="and above the trigger steps")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([str(c) for c in cells])
    ax[1].set_xlabel("cell (onia grid)")
    ax[1].set_ylabel("million pairs in 250 million events")
    ax[1].set_title("(b) the step cut keeps eight cells, as for J/psi and psi(2S)")
    ax[1].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Upsilon(1S) particle gun: 250 million events give 55.5 million pairs above the steps in eight cells", y=0.99)
    out = os.path.join(FIG, "upsilon_gun.png")
    fig.savefig(out, dpi=180)
    print("wrote", out, fig.get_size_inches() * 180)


if __name__ == "__main__":
    main()

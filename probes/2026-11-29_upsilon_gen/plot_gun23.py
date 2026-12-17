# -*- coding: utf-8 -*-
"""Samples for the three Upsilon lines (2026-12-01)."""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
FIG = os.path.join(ROOT, "figures", "2026-12-01_upsilon_gen")
STATES = [("1S", r"D:\otus_program_data\UPS1S", 9.4603, "upsilon_sample.json", 9.2103, 9.7103, "#3B82F6"),
          ("2S", r"D:\otus_program_data\UPS2S", 10.02326, "upsilon2s_sample.json", 9.7733, 10.2733, "#8B5CF6"),
          ("3S", r"D:\otus_program_data\UPS3S", 10.3552, "upsilon3s_sample.json", 10.1052, 10.6052, "#10B981")]
COLS = 16
CELLS = [2, 3, 7, 8, 12, 13, 17, 18]


def main():
    edges = np.arange(9.0, 10.801, 0.002)
    fig, ax = plt.subplots(1, 2, figsize=(15.2, 4.6), gridspec_kw=dict(left=0.065, right=0.985, wspace=0.20))
    for tag, folder, pole, jf, lo, hi, col in STATES:
        d = json.load(open(os.path.join(HERE, jf), encoding='utf-8'))
        paths = sorted(glob.glob(os.path.join(folder, 'hi_*.bin')))[:3]
        m = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, COLS)[:, 0] for p in paths])
        h, _ = np.histogram(m, bins=edges)
        ax[0].stairs(h / max(h.max(), 1), edges, color=col, label='Upsilon(' + tag + ')')
        ax[0].axvline(pole, color=col, lw=1.0, alpha=0.6)
        ax[0].axvline(lo, color=col, ls=':', lw=1.0, alpha=0.8)
        ax[0].axvline(hi, color=col, ls=':', lw=1.0, alpha=0.8)
        x = np.arange(len(CELLS))
        vals = [d['per_cell_window_steps'][str(c)] / 1e6 for c in CELLS]
        off = {'1S': -0.26, '2S': 0.0, '3S': 0.26}[tag]
        ax[1].bar(x + off, vals, width=0.25, color=col, label=tag)
    ax[0].set_yscale('log')
    ax[0].set_ylim(0.5e-4, 2.0)
    ax[0].set_xlabel('reconstructed dimuon mass [GeV]')
    ax[0].set_ylabel('rows per 2 MeV, scaled to the peak')
    ax[0].set_title('(a) the three peaks; the dotted lines are the pole +- 0.25 windows of the old table')
    ax[0].legend(loc='upper left', fontsize=8.5)
    ax[1].set_xticks(np.arange(len(CELLS)))
    ax[1].set_xticklabels([str(c) for c in CELLS])
    ax[1].set_xlabel('cell (onia grid)')
    ax[1].set_ylabel('million pairs above the steps, 250 million events')
    ax[1].set_title('(b) above the steps every line keeps the same eight cells')
    ax[1].legend(loc='upper right', fontsize=8.5)
    fig.suptitle('Upsilon samples for the three lines: 250 million events each, 55.5 to 56.2 million pairs above the steps', y=0.99)
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, 'upsilon_gen_three_lines.png')
    fig.savefig(out, dpi=180)
    print('wrote', out, fig.get_size_inches() * 180)


if __name__ == '__main__':
    main()
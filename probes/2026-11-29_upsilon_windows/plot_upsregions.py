# -*- coding: utf-8 -*-
"""The Upsilon range above the trigger steps: data, the three model lines, and the candidate regions."""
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
FIG = os.path.join(ROOT, "figures", "2026-12-01_upsilon_windows")
WIN = [(9.2103, 9.7103), (9.7418, 10.18923), (10.18923, 10.5214)]
BANDS = [(8.96, 9.2103), (10.5214, 10.7714)]
COLS = [('#3B82F6', '1S'), ('#8B5CF6', '2S'), ('#10B981', '3S')]


def main():
    d = np.load(os.path.join(ROOT, 'probes', '2026-11-29_upsilon_windows', 'ups_hist_steps.npz'))
    os_, ss_, e = d['os'].sum(axis=0), d['ss'].sum(axis=0), d['edges']
    c = 0.5 * (e[1:] + e[:-1])
    m = json.load(open(os.path.join(ROOT, 'probes', '2026-11-29_upsilon_gen', 'ups_model_hist.json')))
    em = np.array(m['edges']); cm = 0.5 * (em[1:] + em[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(15.4, 4.8), gridspec_kw=dict(left=0.06, right=0.985, wspace=0.18))
    for lo, hi in BANDS:
        ax[0].axvspan(lo, hi, color='#94A3B8', alpha=0.22, lw=0)
        ax[1].axvspan(lo, hi, color='#94A3B8', alpha=0.22, lw=0)
    for (lo, hi), col in zip(WIN, ['#3B82F6', '#8B5CF6', '#10B981']):
        ax[0].axvspan(lo, hi, color=col, alpha=0.10, lw=0)
        ax[1].axvspan(lo, hi, color=col, alpha=0.10, lw=0)
    ax[0].stairs(os_, e, color='#1F2937', label='opposite sign (all pairs above the steps)')
    ax[0].stairs(ss_, e, color='#EF4444', label='same sign (times ten)')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('reconstructed dimuon mass [GeV]')
    ax[0].set_ylabel('pairs per 20 MeV above the steps')
    ax[0].set_title('(a) data above the steps: three peaks, no structure above the third')
    ax[0].legend(loc='upper left', fontsize=8.5)
    for col, st in COLS:
        h = np.array(m['states'][st]['hist'])
        ax[1].stairs(h / h.sum() * 1e6, em, color=col, label='Upsilon(' + st + ') model, scaled')
    ax[1].set_yscale('log')
    ax[1].set_ylim(0.05, 3.0e5)
    ax[1].set_xlabel('reconstructed dimuon mass [GeV]')
    ax[1].set_ylabel('rows per 5 MeV, scaled to one million')
    ax[1].set_title('(b) the three model lines: radiation only goes down, so the leaks are one way')
    ax[1].legend(loc='upper right', fontsize=8.5)
    for a in ax:
        a.set_xlim(8.95, 10.78)
    fig.suptitle('The Upsilon range above the trigger steps, with the candidate windows (coloured) and control bands (grey)', y=0.99)
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, 'ups_regions.png')
    fig.savefig(out, dpi=180)
    print('wrote', out, fig.get_size_inches() * 180)


if __name__ == '__main__':
    main()
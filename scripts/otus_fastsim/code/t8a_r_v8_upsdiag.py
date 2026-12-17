# -*- coding: utf-8 -*-
"""T8a-r V8 diagnostic: single-CB data anchors for Upsilon(1S).

The V8 primary comparison uses the data table of V3/U4, whose Upsilon width
comes from the joint 1S+2S+3S fit.  The prediction histogram contains only the
1S, so the V8 prediction is fitted with a single CB; to quantify the model
mismatch this script refits the *data* histogram of each usable Upsilon cell
with the same single-CB model (Poisson) over 9.10-9.86 GeV.

This is a diagnostic only: it changes no pre-registered rule and is not used to
adjust the V8 primary numbers.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors import fit as fitmod
from otus_fastsim.anchors.fit import WINDOWS

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_HIST = 'D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz'
ALPHA_UPS = (1.3818328211835402, 29.853843142828072)


def main() -> int:
    d = np.load(os.path.join(PROJECT, DATA_HIST))
    hist = d['hist_ups']
    edges = d['edges_ups']
    lo, hi, bw = WINDOWS['ups']
    i0 = int(round((9.10 - lo) / bw)); i1 = int(round((9.86 - lo) / bw))
    centres = 0.5 * (edges[:-1] + edges[1:])
    out = {'task': 'T8a-r', 'step': 'V8', 'diagnostic': 'single-CB data anchors for Upsilon(1S)',
           'window': [9.10, 9.86], 'alpha': ALPHA_UPS[0], 'n': ALPHA_UPS[1], 'cells': {}}
    for ieta, ipt in cellgrid.cells_for('onia'):
        idx = cellgrid.cell_index(ieta, ipt)
        c = hist[idx][i0:i1]
        if c.sum() < 500:
            continue
        res = fitmod.fit_poisson_data(c, 'ups1s', alpha=ALPHA_UPS[0], n=ALPHA_UPS[1],
                                      background='quadratic', sigma0=0.09)
        out['cells']['e%d_p%d' % (ieta, ipt)] = {
            'mu_MeV': float(res.params[1]) * 1000.0, 'sigma_MeV': float(res.params[2]) * 1000.0,
            'mu_err_MeV': float(res.errors[1]) * 1000.0, 'sigma_err_MeV': float(res.errors[2]) * 1000.0,
            'chi2_ndf': float(res.chi2_ndf), 'converged': bool(res.converged),
            'at_bound': {str(k): bool(v) for k, v in res.at_bound.items()},
            'n_window': float(c.sum())}
    path = os.path.join(PROJECT, 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_ups_singlecb_diag.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2, allow_nan=True)
    print(json.dumps({k: {'mu': round(v['mu_MeV'], 2), 'sigma': round(v['sigma_MeV'], 2)}
                      for k, v in out['cells'].items()}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
# -*- coding: utf-8 -*-
"""V7 (2): Upsilon(1S) closure with the single-CB estimator (V4 task item 2).

The O and E chains were filled with the joint 1S+2S+3S fit window ('ups',
8.5-11.0 GeV, 2500 bins).  This script selects the anchor cells that carry a
constrained sigma (all onia cells minus the blocked p1 cells), sums their
histograms, slices the ups1s-only window (9.10-9.86 GeV, 760 bins) and fits a
single Crystal Ball with alpha/n fixed to the T8a Upsilon values on *both* legs.
The closure quantity is (E-O)/O of the fitted peak position and width.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors import fit

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ALPHA_UPS = 1.3818328211835402
N_UPS = 29.853843142828072
UPS_WINDOW = (8.5, 11.0, 0.0010)
SUB_WINDOW = (9.10, 9.86, 0.0010)
NB = 2500
SEED_BOOT = 20271501


def load_chain(path, region):
    d = np.load(path)
    p = region + '__'
    if region + '__global_bin' in d:
        return d[region + '__global_bin'], d[region + '__event_index'], d[region + '__weight']
    return d['global_bin'], d['event_index'], d['weight']


def hist_all(gb, w):
    return np.bincount(gb, weights=w, minlength=cellgrid.N_CELLS * NB).astype(np.float64)


def sub_hist(gb, w, keep_cells):
    cell = gb // NB
    binidx = gb % NB
    keep = np.isin(cell, keep_cells)
    i0 = int(round((SUB_WINDOW[0] - UPS_WINDOW[0]) / UPS_WINDOW[2]))
    n = int(round((SUB_WINDOW[1] - SUB_WINDOW[0]) / UPS_WINDOW[2]))
    ok = keep & (binidx >= i0) & (binidx < i0 + n)
    c = np.bincount(binidx[ok] - i0, weights=w[ok], minlength=n).astype(np.float64)
    c2 = np.bincount(binidx[ok] - i0, weights=np.square(w[ok]), minlength=n).astype(np.float64)
    return c, c2


def fit_one(c, c2):
    return fit.multi_start(fit.fit_weighted_sim, c, c2, 'ups1s', alpha=ALPHA_UPS, n=N_UPS,
                           background='quadratic', sigma0s=(0.05, 0.10, 0.20, 0.30))


def summary(res):
    d = res.as_dict()
    p = d['params']
    return {'params': p, 'errors': d['errors'], 'chi2_ndf': d['chi2_ndf'],
            'objective': d['objective'], 'converged': d['converged'], 'at_bound': d['at_bound'],
            'statistic': d['extra'].get('statistic'), 'sigma0_best': d['extra'].get('sigma0_best')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--o-npz', required=True)
    ap.add_argument('--e-npz', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--drop-cells', default='1,6,11,16')
    ap.add_argument('--n-boot', type=int, default=100)
    ap.add_argument('--out', default='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s.json')
    args = ap.parse_args()
    t0 = time.time()
    drop = [int(x) for x in args.drop_cells.split(',') if x.strip()]
    keep = [cellgrid.cell_index(i, j) for i, j in cellgrid.cells_for('onia') if cellgrid.cell_index(i, j) not in drop]

    gb_o, ev_o, w_o = load_chain(os.path.join(PROJECT, args.o_npz), 'ups')
    gb_e, ev_e, w_e = load_chain(os.path.join(PROJECT, args.e_npz), 'ups')
    co, co2 = sub_hist(gb_o, w_o, keep)
    ce, ce2 = sub_hist(gb_e, w_e, keep)
    ro = fit_one(co, co2)
    re = fit_one(ce, ce2)
    mo, me = summary(ro), summary(re)
    rel = {'rel_mu_pct': 100.0 * (me['params']['mu'] / mo['params']['mu'] - 1.0),
           'rel_sigma_pct': 100.0 * (me['params']['sigma'] / mo['params']['sigma'] - 1.0)}

    case = {'task': 'T8a-r V7', 'step': 'Upsilon(1S) single-CB closure', 'region': 'ups1s',
            'tag': args.tag, 'n_entries_O': int(gb_o.size), 'n_entries_E': int(gb_e.size),
            'drop_cells': drop, 'cells_used': keep, 'estimator': 'single CB, alpha/n fixed (T8a Upsilon 1S), Pearson weighted chi2',
            'alpha': ALPHA_UPS, 'n': N_UPS, 'window_GeV': list(SUB_WINDOW),
            'O': mo, 'E': me, 'merged': {'mu_O': mo['params']['mu'], 'mu_E': me['params']['mu'],
                                       'sigma_O': mo['params']['sigma'], 'sigma_E': me['params']['sigma'],
                                       'rel_mu_pct': rel['rel_mu_pct'], 'rel_sigma_pct': rel['rel_sigma_pct'],
                                       'chi2_ndf_O': mo['chi2_ndf'], 'chi2_ndf_E': me['chi2_ndf']},
            'flag': {'mu_significant': abs(rel['rel_mu_pct']) > 0.05,
                     'sigma_significant': abs(rel['rel_sigma_pct']) > 1.0}}

    if args.n_boot > 0:
        n_events = int(max(ev_o.max(), ev_e.max())) + 1
        rng = np.random.default_rng(SEED_BOOT)
        mus, sigs = [], []
        n_ok = 0
        for _ in range(args.n_boot):
            mult = rng.multinomial(n_events, np.full(n_events, 1.0 / n_events))
            multi_o = mult[ev_o]
            multi_e = mult[ev_e]
            c1, c12 = sub_hist(gb_o, w_o * multi_o, keep)
            c2, c22 = sub_hist(gb_e, w_e * multi_e, keep)
            try:
                r1 = fit_one(c1, c12)
                r2 = fit_one(c2, c22)
            except Exception as exc:  # pragma: no cover
                print('boot failed:', exc)
                continue
            p1, p2 = r1.as_dict()['params'], r2.as_dict()['params']
            mus.append(100.0 * (p2['mu'] / p1['mu'] - 1.0))
            sigs.append(100.0 * (p2['sigma'] / p1['sigma'] - 1.0))
            n_ok += 1
        mus = np.asarray(mus)
        sigs = np.asarray(sigs)
        case['bootstrap'] = {'n_boot': args.n_boot, 'seed': SEED_BOOT, 'n_ok': n_ok,
                             'rel_mu_pct_mean': float(mus.mean()) if n_ok else None,
                             'rel_mu_pct_err': float(mus.std(ddof=1)) if n_ok > 1 else None,
                             'rel_sigma_pct_mean': float(sigs.mean()) if n_ok else None,
                             'rel_sigma_pct_err': float(sigs.std(ddof=1)) if n_ok > 1 else None,
                             'rel_mu_q16': float(np.quantile(mus, 0.16)) if n_ok else None,
                             'rel_mu_q84': float(np.quantile(mus, 0.84)) if n_ok else None,
                             'rel_sigma_q16': float(np.quantile(sigs, 0.16)) if n_ok else None,
                             'rel_sigma_q84': float(np.quantile(sigs, 0.84)) if n_ok else None}
    else:
        case['bootstrap'] = None
    case['wall_s'] = time.time() - t0

    dest = os.path.join(PROJECT, args.out)
    payload = {'cases': {}, 'model': {'region': 'ups1s', 'alpha': ALPHA_UPS, 'n': N_UPS,
                                       'window': SUB_WINDOW, 'bin_width': SUB_WINDOW[2]}}
    if os.path.exists(dest):
        with open(dest, 'r', encoding='utf-8') as fh:
            payload = json.load(fh)
    payload['cases']['conia_ups1s_' + args.tag] = case
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, allow_nan=True)
    print(json.dumps({'tag': args.tag, 'merged': case['merged'], 'flag': case['flag'],
                      'boot': case['bootstrap'], 'wall_s': case['wall_s']}, indent=2, allow_nan=True))


if __name__ == '__main__':
    main()
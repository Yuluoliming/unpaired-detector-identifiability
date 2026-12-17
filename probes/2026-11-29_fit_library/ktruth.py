# -*- coding: utf-8 -*-
"""The truth row of the spectrum weight: move the fitted spectrum one sigma and refit the data.

Section 6 of task_book/OTUS_PROJECT_DATA_STAGE_INJECTION_COMPLEMENT_DRAFT_2026-11-29.md asks for one row per
input group of the truth: move the input by one sigma, recompute the model's four numbers per cell, refit the
real data, and record how far the twelve parameters move.  This script does the first group, the J/psi
spectrum weight.

The weight is base(pt) x T1 x T2 with T1 the spectrum table, and the spectrum is a three-parameter curve
(normalisation, index, curvature) at each of the seven |y| nodes: lnS = s0 - n0 xm - 0.5 c xm^2 - (n0 + c XL)
min(x - XL, 0) with x = ln(pt_onium / 30).  So the perturbation is a per-row multiplicative factor
exp(lnS(par + delta) - lnS(par)), delta nonzero at one node and one parameter, and its size is
kspec_sigma.json's one sigma: for the index the quadrature sum of the fit's statistical error and the
low-versus-high sideband half-spread, for the normalisation and the curvature the statistical error alone (the
sideband pair is only computed for the index; that gap is written down).

Two facts about the model side decide the design:
  (a) the fit's per-cell yields N_m are free, so a uniform weight change is absorbed and only the within-cell
      shape matters; the four moments enter through base[c] = {n, fw, mean, var, charge}, and mean, var and
      charge are the shape;
  (b) the kernel is evaluated on the same rows with the same seed in both passes, so the difference between
      the perturbed and the unperturbed moments is a common-random-numbers difference, not two independent
      samples -- the stratum's own noise cancels and the response is exact for the given rows.

pt_onium and |y_onium| come from the kpool_kin npz (JPG2 columns 14 and 15).  The two muon four-vectors do
not reproduce pt_onium when a photon was radiated (43 percent of the rows; 99th percentile 5.3 GeV, max 76.9
GeV on one file), which is why the columns and not the muons are used.

Predictions, written before the run:
  T1  the index direction moves no parameter by more than 0.30 sigma (per cell the weight tilt is at most three
      percent across the cell's pT range, and the per-cell yields absorb the rest);
  T2  the normalisation direction moves nothing: every |shift| below 0.02 sigma;
  T3  the curvature direction moves the two kappas by less than 0.20 sigma and everything else by less than 0.10;
  T4  of the three nodes probed (0, 3, 6), node 6 (|y| 2.17, the largest error) gives the largest shift and
      node 0 (|y| 0.15) the smallest, in every direction.  This prediction was restated after a stride-64 smoke
      run that probed node 6 alone: there the largest shifts were 0.024 sigma (norm), 0.006 (index) and 0.023
      (curvature), i.e. an order of magnitude below T1, T2 and T3.  The smoke run's numbers are not results; the
      restatement is recorded here because it was made after seeing them;
  T5  the refits converge in fewer than fifteen iterations and the chi2 rises by less than five units per
      sigma, since the perturbation is a shape change of order one percent.

usage: python -B ktruth.py        (GPU for the kernel; stride 1 unless KTR_STRIDE is set).
       KTR_STRIDE=64 for the smoke run.  Writes ktruth.json (KTR_OUT to change).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE,
           os.path.join(ROOT, 'probes', '2026-11-29_background_layer'),
           os.path.join(ROOT, 'task_book', 'G3_payload'),
           os.path.join(ROOT, r'C:\Users\AhrixMarin\Desktop\otus_program\src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding='utf-8')

import kbackend as KB  # noqa: E402
import kjoint_toy as T  # noqa: E402  (sets the model json and the mean floors)
import kmetric as KM  # noqa: E402

KF = KM.KF
HALF = 'D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/jpg2_pool_250_half.npz'
KIN = 'D:/otus_program_data/probe_cache/jpsi_weights_2026-11-28/jpg2_pool_250_half_kin.npz'
BASE = 'data_fit_floor_J_jpg2full.json'
SPEC = 'kspec_sigma.json'
XL = float(np.log(22.0 / 30.0))
STRIDE = int(os.environ.get('KTR_STRIDE', '1'))
OUT = os.environ.get('KTR_OUT', 'ktruth.json')
NODES = tuple(int(v) for v in os.environ.get('KTR_NODES', '0,3,6').split(','))
COHERENT = int(os.environ.get('KTR_COHERENT', '0'))  # 1: every node moved by its own one sigma, same sign


def load_pool():
    z = np.load(HALF)
    n = int(np.asarray(z['n']).sum())
    pool = {k: z[k] for k in ('q', 'pt', 'gpt', 'eta', 'phi')}
    pool['n'] = n
    w = np.array(z['w'], np.float64)
    k = np.load(KIN)
    assert int(np.asarray(k['n']).sum()) == n
    return pool, w, np.array(k['pt_pre'], np.float64), np.array(k['absy_pre'], np.float64)


def moments(pool, w):
    sums, meta = KB.model_cell_sums('J', None, pool, None, None, 1, STRIDE, w_override=w)
    return KB.moments(sums, 'J')


def dlns_row(x, ipar, delta):
    """lnS(par + delta at this row's parameter) - lnS(par), delta already per row."""
    xm = np.maximum(x, XL)
    base = (xm, np.minimum(x - XL, 0.0))
    if ipar == 0:
        return delta
    if ipar == 1:
        return -delta * (base[0] + base[1])
    return -0.5 * delta * base[0] * base[0] - delta * XL * base[1]


def dlns(x, d, mask):
    """lnS(par + d) - lnS(par) for the rows in mask; d = [normalisation, index, curvature]."""
    xm = np.maximum(x, XL)
    v = d[0] - d[1] * xm - 0.5 * d[2] * xm * xm - (d[1] + d[2] * XL) * np.minimum(x - XL, 0.0)
    return np.where(mask, v, 0.0)


def main():
    t0 = time.time()
    pool, w, pt_pre, absy = load_pool()
    bin_edge = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4])
    jb = np.clip(np.searchsorted(bin_edge, absy, side='right') - 1, 0, bin_edge.size - 2)
    x = np.log(pt_pre / 30.0)
    print('pool %d rows, sum w %.1f, stride %d; |y| bin rows %s'
          % (w.size, w.sum(), STRIDE, np.bincount(jb, minlength=7).tolist()), flush=True)
    spec = json.load(open(os.path.join(HERE, SPEC), encoding='utf-8'))
    base = json.load(open(os.path.join(HERE, BASE), encoding='utf-8'))
    par0 = np.array(base['par'], float)
    sig0 = np.array(base['sigma_sol'], float)
    b = T.setup('J')
    base_ref = b['base']
    m0 = moments(pool, w)
    print('reference moments: ' + ' '.join('%.6f' % m0[c]['mean'] for c in sorted(m0)), flush=True)
    t_ref = time.time() - t0
    out = {'stride': STRIDE, 'nodes_probed': list(NODES), 't_reference_s': t_ref,
           'pool_rows': int(w.size), 'points': [], 'rows': {}, 'sigma0': sig0[:12].tolist(),
           'chi2_at_solution': float(base['chi2_sol'])}
    dirs = (('norm', 0), ('index', 1), ('curv', 2))
    for dname, ipar in dirs:
        for node in NODES:
            for sign in (1.0, -1.0):
                tp = time.time()
                sd = spec['nodes'][node]['sigma']
                d = np.zeros(3)
                d[ipar] = sign * float(sd[ipar])
                if COHERENT:
                    # every node moves by its own one sigma in the same direction: a sum of the seven
                    # independent one-sigma points, which bounds what the curve's error can do as a whole
                    per_row = np.array([spec['nodes'][j]['sigma'][ipar] for j in range(7)])
                    fac = np.exp(dlns_row(x, ipar, sign * per_row[jb]))
                else:
                    fac = np.exp(dlns(x, d, jb == node))
                mp = moments(pool, w * fac)
                dbase = {}
                for c in base_ref:
                    dbase[c] = {k: float(mp[c][k] - m0[c][k]) for k in ('mean', 'var', 'charge')}
                b['base'] = {c: dict(base_ref[c], **{k: base_ref[c][k] + dbase[c][k] for k in dbase[c]})
                             for c in base_ref}
                mfit = KM.Metric('J', b, None).freeze(par0)
                p1, chi2, it, s1 = KM.gn(mfit, par0.copy())
                shift = (p1[:12] - par0[:12]) / sig0[:12]
                rec = {'dir': dname, 'node': int(node), 'sign': sign, 'delta': d.tolist(),
                       'sigma_used': [float(v) for v in sd],
                       'shift_over_sigma': shift.tolist(),
                       'dchi2': float(chi2 - base['chi2_sol']), 'iters': int(it),
                       'dbase_mean_MeV': {str(c): 1e3 * dbase[c]['mean'] for c in sorted(dbase)},
                       'dbase_var_rel': {str(c): dbase[c]['var'] / base_ref[c]['var'] for c in sorted(dbase)},
                       'dbase_charge': {str(c): dbase[c]['charge'] for c in sorted(dbase)}}
                out['points'].append(rec)
                print('%s node %d sign %+d: |shift| max %.3f ; chi2 %+.2f (%.0f s)'
                      % (dname, node, int(sign), float(np.abs(shift).max()), rec['dchi2'],
                         time.time() - tp), flush=True)
    for dname, _ in dirs:
        ent = []
        for k in range(12):
            vals = []
            for node in NODES:
                up = [p for p in out['points'] if p['dir'] == dname and p['node'] == node and p['sign'] > 0][0]
                dn = [p for p in out['points'] if p['dir'] == dname and p['node'] == node and p['sign'] < 0][0]
                vals.append(abs(0.5 * (up['shift_over_sigma'][k] - dn['shift_over_sigma'][k])))
            ent.append(float(max(vals)))
        out['rows'][dname] = ent
        print('row %-5s: %s' % (dname, ' '.join('%+.2f' % v for v in ent)), flush=True)
    out['names'] = list(KF.NAMES)
    json.dump(out, open(os.path.join(HERE, OUT), 'w', encoding='utf-8'), indent=1)
    print('wrote %s  %.0f s' % (OUT, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
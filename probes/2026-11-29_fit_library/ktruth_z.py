# -*- coding: utf-8 -*-
"""The truth row of the Z angular coefficients: move A0..A4 by one sigma and refit the data.

Section 6 of task_book/OTUS_PROJECT_DATA_STAGE_INJECTION_COMPLEMENT_DRAFT_2026-11-29.md asks for one row
per input group of the truth: move the input by one sigma, recompute the model's four numbers per cell,
refit the real data, and record how far the twelve parameters move.  This is the second group, the ATLAS
angular coefficients A0 to A4.

The Z model in the fit is unweighted, and the data-stage weight A x T x U sits in the table as the
"model weight (v5)" row (Z side: at most 0.067 sigma, ksyst_weight_Z.json).  So the truth row is the
additional one-sigma sensitivity around the measured central values: the baseline is the A x T x U model
at the central A, each point moves one coefficient by its own per-bin error in every bin at once (the fully
correlated direction), and the shift is the difference of the refitted twelve parameters from the refit
under the central A.  The central-value row and this row add in quadrature if the data stage ever applies
the weight instead of absorbing it in the per-cell yields.

The weight is w = clip(f_t / f_o, 0.2, 5) x T x U with f = 1 + c^2 + sum_i A_i H_i (zang.make_wfun): f_t
uses the measured ATLAS table, f_o the sample's own coefficients, H the eight Collins-Soper harmonics, and
T and U the pair-pT/|y| and softer-muon tables.  Only A0 to A4 are moved; A5 to A7 stay at their measured
values, exactly as in the central weight.  The whitening is frozen once at the central-A base and reused by
every point, so the differences are the base shifts alone.

Predictions, written before the run (2026-11-29 11:1x PST):
  KA1 the pool and the kernel, with the A x T x U weight at the central values, reproduce zuw.json's
      window-mean and relative-variance shifts in every Z cell to 1e-6.  Probability 0.9.
  KA2 leaving the base alone reproduces the adopted chi2_sol 169.6699 and moves no parameter by more than
      1e-3 sigma.  Probability 0.95.
  Z1  every single one-sigma point moves every parameter by less than 0.05 sigma.  Probability 0.8
      (the central row is 0.067 sigma and one sigma of one coefficient is a few per cent of its value).
  Z2  the quadrature row stays below 0.06 sigma at every parameter, i.e. the Z side of the truth class is
      no larger than the J/psi side's 0.061.  Probability 0.7.
  Z3  of the five directions A0 gives the largest row and A4 the second largest.  Probability 0.6.
  Z4  each refit raises the chi2 by less than 3 units.  Probability 0.85.

usage: python -B ktruth_z.py        (GPU for the kernel; stride 2 unless KTZ_STRIDE is set).
       KTZ_SMOKE=1 -> stride 64 and only A0, for a timing run.  Writes ktruth_z.json (KTZ_OUT to change).
"""
import glob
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

import zang as Z  # noqa: E402
import zuw as ZW  # noqa: E402
import kbackend as KB  # noqa: E402
import kmetric as KM  # noqa: E402  (sets the two mean floors)

KF = KM.KF
T = KM.T
BASE = 'data_fit_floor_Z.json'
SMOKE = int(os.environ.get('KTZ_SMOKE', '0'))
STRIDE = int(os.environ.get('KTZ_STRIDE', '64' if SMOKE else '2'))
NFILES = int(os.environ.get('KTZ_FILES', '24'))
NOWN = int(os.environ.get('KTZ_OWN', '8'))
COEFS = (0,) if SMOKE else (0, 1, 2, 3, 4)
OUT = os.environ.get('KTZ_OUT', 'ktruth_z.json')
FREEZE_PER_POINT = int(os.environ.get('KTZ_FREEZE', '0'))  # 1: refreeze the whitening at each point's base
REC = np.load(ZW.RECIPE)
t0 = time.time()


def load_own(tab):
    fr = sorted(glob.glob(os.path.join(Z.DATADIR, 'full_*.bin')))[:NOWN]
    print('own coefficient table from %d full files (%.0f s)' % (len(fr), time.time() - t0), flush=True)
    return {'ATLAS': Z.accum(fr, tab['ATLAS_regularised'])}


def build(src, A_t, A_o, val, err):
    """The pool and everything the weight needs, one pass over the part files."""
    ny, npt = len(src['y_bins']), len(src['pt_edges']) - 1
    fs = sorted(glob.glob(os.path.join(Z.DATADIR, 'part_*.bin')))[:NFILES]
    print('pool from %d part files; A table %d x %d' % (len(fs), ny, npt), flush=True)
    parts = {k: [] for k in ('q', 'pt', 'gpt', 'eta', 'phi')}
    num0, den0, tu = [], [], []
    dl = {i: [] for i in COEFS}
    neg = []
    clipped, nrow = 0, 0
    for p in fs:
        a, col = Z.read(p)
        n = a.shape[0]
        c, phi, _ = Z.cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
        ptb, absyb = col(14), np.abs(col(15))
        ip, iy, _, _ = Z.binning(src, ptb, absyb)
        ci, cj = np.clip(iy, 0, ny - 1), ip
        H = Z.harmonics(c, phi)                       # (8, n)
        base = 1.0 + c * c
        num = base + (A_t[ci, cj, :] * H.T).sum(axis=1)
        den = base + (A_o[ci, cj, :] * H.T).sum(axis=1)
        wA = np.clip(num / np.clip(den, 1e-3, None), 0.2, 5.0)
        clipped += int(((wA <= 0.2) | (wA >= 5.0)).sum())
        pt1, pt2 = col(3), col(7)
        lo, hi = np.minimum(pt1, pt2), np.maximum(pt1, pt2)
        t = ZW.t_of(REC, col(1), np.abs(col(2)))
        u = ZW.u_of(REC, lo, hi)
        for i in COEFS:
            e = np.where(np.isfinite(val[i][ci, cj]), err[i][ci, cj], 0.0)
            dl[i].append((e * H[i]).astype(np.float32))
        neg.append(iy < 0)
        num0.append(num)
        den0.append(den)
        tu.append(t * u)
        cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
        parts['q'].append(cat(6, 10).astype(np.int8))
        parts['pt'].append(cat(3, 7).astype(np.float32))
        parts['gpt'].append(cat(3, 7).astype(np.float64))
        parts['eta'].append(cat(4, 8).astype(np.float32))
        parts['phi'].append(cat(5, 9).astype(np.float32))
        nrow += n
        del a, c, phi, H, num, den, wA, t, u
        print('  %s  %d rows (%.0f s)' % (os.path.basename(p), n, time.time() - t0), flush=True)
    pool = {k: np.concatenate(v) for k, v in parts.items()}
    pool['n'] = int(pool['gpt'].size // 2)
    out = {'pool': pool, 'num0': np.concatenate(num0), 'den0': np.concatenate(den0),
           'tu': np.concatenate(tu), 'neg': np.concatenate(neg),
           'd': {i: np.concatenate(v) for i, v in dl.items()},
           'nodes': None, 'clipped': clipped, 'rows': nrow,
           'sigma_grid': {str(i): {'min': float(np.nanmin(err[i][np.isfinite(val[i])])),
                                   'max': float(np.nanmax(err[i][np.isfinite(val[i])]))} for i in COEFS}}
    return out


def weights(pl, i=None, sign=0.0):
    num = pl['num0'] if i is None else pl['num0'] + sign * pl['d'][i].astype(np.float64)
    wA = np.clip(num / np.clip(pl['den0'], 1e-3, None), 0.2, 5.0)
    wA[pl['neg']] = 1.0
    return wA * pl['tu']


def moments(pl, w):
    sums, meta = KB.model_cell_sums('Z', pl['pool'], None, None, None, 1, STRIDE, w_override=w)
    return KB.moments(sums, 'Z')


def main():
    tab = json.load(open(Z.TAB, encoding='utf-8'))
    own = load_own(tab)
    tgt = Z.target_tables(tab, own)
    src = tab['ATLAS_regularised']
    val = {i: np.array(src['A%d' % i]['value'], float) for i in COEFS}
    err = {i: np.array(src['A%d' % i]['error'], float) for i in COEFS}
    for i in COEFS:
        assert val[i].shape == err[i].shape, 'value/error shape mismatch for A%d' % i
    pl = build(src, tgt['ATLAS']['A'], own['ATLAS']['A'], val, err)
    base = json.load(open(os.path.join(HERE, BASE), encoding='utf-8'))
    par0 = np.array(base['par'], float)
    sig0 = np.array(base['sigma_sol'], float)
    b = T.setup('Z')
    base_ref = b['base']
    print('pool %d pairs, stride %d, clipped rows %d of %d' % (pl['pool']['n'], STRIDE, pl['clipped'], pl['rows']),
          flush=True)
    m_plain = moments(pl, None)
    m_c = moments(pl, weights(pl))
    dm = {c: float(m_c[c]['mean'] - m_plain[c]['mean']) for c in m_c}
    dv = {c: float(m_c[c]['var'] / m_plain[c]['var'] - 1.0) for c in m_c}
    zw = json.load(open(os.path.join(HERE, 'zuw.json'), encoding='utf-8'))
    ka = {'dmean': 0.0, 'dvar': 0.0}
    for c in m_c:
        s = zw['shift']['ATU'].get(str(c))
        if s is None:
            continue
        ka['dmean'] = max(ka['dmean'], abs(dm[c] - float(s['dmean'])))
        ka['dvar'] = max(ka['dvar'], abs(dv[c] - float(s['dvar'])))
    print('KA1 largest |dmean - zuw| %.3e GeV, |dvar - zuw| %.3e  (%.0f s)'
          % (ka['dmean'], ka['dvar'], time.time() - t0), flush=True)

    def shifted(dbase):
        out = {}
        for c in base_ref:
            d = dict(base_ref[c])
            d.update({k: base_ref[c][k] + dbase[c][k] for k in dbase[c]})
            out[c] = d
        return out

    b_c = dict(b)
    b_c['base'] = shifted({c: {k: 0.0 for k in ('mean', 'var', 'charge')} for c in base_ref})
    mfit = KM.Metric('Z', b_c, None).freeze(par0)
    C4 = mfit.C4
    p_rep, chi_rep, it_rep, _ = KM.gn(mfit, par0.copy())
    ka2_shift = float(np.abs((p_rep[:12] - par0[:12]) / sig0[:12]).max())
    print('KA2 reproduce: chi2 %.4f (adopted %.4f), largest move %.2e sigma'
          % (chi_rep, base['chi2_sol'], ka2_shift), flush=True)

    def refit(dbase):
        bb = dict(b)
        bb['base'] = shifted(dbase)
        m = KM.Metric('Z', bb, None)
        if FREEZE_PER_POINT:
            m.freeze(par0)
        else:
            m.C4 = C4
        return KM.gn(m, par0.copy())

    db_c = {c: {'mean': dm[c], 'var': float(m_c[c]['var'] - m_plain[c]['var']), 'charge': float(m_c[c]['charge'] - m_plain[c]['charge'])}
            for c in base_ref}
    p_c, chi_c, it_c, sig_c = refit(db_c)
    print('central A: chi2 %.3f  |shift| max %.3f sigma (%.0f s)'
          % (chi_c, float(np.abs((p_c[:12] - par0[:12]) / sig0[:12]).max()), time.time() - t0), flush=True)
    out = {'stride': STRIDE, 'files': NFILES, 'own_files': NOWN, 'coefs': list(COEFS),
           'pool_pairs': pl['pool']['n'], 'clipped_rows': pl['clipped'], 'pool_rows': pl['rows'],
           'sigma_grid': pl['sigma_grid'], 'known': {'KA1': ka, 'KA2_reproduce': {'chi2': chi_rep,
           'adopted': float(base['chi2_sol']), 'shift_over_sigma': ka2_shift}},
           'weights': {'mean_A_central': float(np.mean(weights(pl)))},
           'central': {'chi2': float(chi_c), 'iters': int(it_c), 'par_theta': p_c[:12].tolist(),
                       'shift_over_sigma': ((p_c[:12] - par0[:12]) / sig0[:12]).tolist()},
           'points': [], 'rows': {}, 'sigma0': sig0[:12].tolist()}
    for i in COEFS:
        for sign in (1.0, -1.0):
            tp = time.time()
            m_p = moments(pl, weights(pl, i, sign))
            db = {c: {'mean': float(m_p[c]['mean'] - m_plain[c]['mean']),
                      'var': float(m_p[c]['var'] - m_plain[c]['var']),
                      'charge': float(m_p[c]['charge'] - m_plain[c]['charge'])} for c in base_ref}
            p, chi2, it, sig = refit(db)
            sh = (p[:12] - p_c[:12]) / sig0[:12]
            rec = {'coef': i, 'sign': sign, 'shift_over_sigma': sh.tolist(),
                   'dchi2': float(chi2 - chi_c), 'iters': int(it),
                   'dbase_mean_MeV': {str(c): 1e3 * (db[c]['mean'] - db_c[c]['mean']) for c in sorted(db)},
                   'dbase_var_rel': {str(c): (db[c]['var'] - db_c[c]['var']) / base_ref[c]['var']
                                     for c in sorted(db)}}
            out['points'].append(rec)
            print('A%d sign %+d: |shift| max %.4f ; chi2 %+.3f (%.0f s)'
                  % (i, int(sign), float(np.abs(sh).max()), rec['dchi2'], time.time() - tp), flush=True)
    for i in COEFS:
        ent = []
        for k in range(12):
            up = [p for p in out['points'] if p['coef'] == i and p['sign'] > 0][0]
            dn = [p for p in out['points'] if p['coef'] == i and p['sign'] < 0][0]
            ent.append(float(max(abs(up['shift_over_sigma'][k]), abs(dn['shift_over_sigma'][k]))))
        out['rows']['A%d' % i] = ent
        print('row A%d: %s' % (i, ' '.join('%.4f' % v for v in ent)), flush=True)
    comb = np.zeros(12)
    for i in COEFS:
        comb += np.array(out['rows']['A%d' % i]) ** 2
    out['row_quadrature'] = np.sqrt(comb).tolist()
    out['row_quadrature_coefs'] = ['A%d' % i for i in COEFS]
    out['names'] = list(KF.NAMES)
    print('quadrature: %s' % ' '.join('%.4f' % v for v in out['row_quadrature']), flush=True)
    json.dump(out, open(os.path.join(HERE, OUT), 'w', encoding='utf-8'), indent=1)
    print('wrote %s  %.0f s' % (OUT, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()

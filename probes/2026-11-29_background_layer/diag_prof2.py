# -*- coding: utf-8 -*-
"""Profile chi2 in Z's resolution scale: is the Hessian's quoted error right, or is the minimum's basin
steeper than the quadratic form? Hold s fixed at offset k * delta, re-fit everything else, report dchi2.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B

RES = 'Z'
TOYS = 5
DELTA = 2.0e-3
recs = B.load()
rs = recs[RES]
truth = [{'N_m': r['fit']['N_m'], 'N_c': r['fit']['N_c'], 'k0': r['fit']['k0'], 'k1': r['fit']['k1']} for r in rs]
N_m0 = [r['fit']['N_m'] for r in rs]

def par0_of(ds=0.0):
    par = [0.0, B.S_TRUE[RES] + ds]
    steps = [1e-5, 1e-5]
    for t in truth:
        par += [t['N_m'], t['N_c'], t['k0'], t['k1']]
        steps += [max(t['N_m'] * 1e-4, 1e-3), max(t['N_c'] * 1e-4, 1e-3), 1e-4, 1e-4]
    return np.array(par), np.array(steps)

def chi2_at(par, data, Cfix):
    r = B.residuals(par, rs, RES, data, 'B', N_m0, Cfix)
    return float(r @ r)

def fit_with_s(par_in, data, sfix=None):
    par = np.array(par_in, dtype=float)
    free = [j for j in range(par.size) if not (sfix is not None and j == 1)]
    if sfix is not None:
        par[1] = sfix
    steps = np.full(par.size, 1e-4)
    steps[0] = 1e-5
    for k_cell, t in enumerate(truth):
        i = 2 + 4 * k_cell
        steps[i] = max(t['N_m'] * 1e-4, 1e-3)
        steps[i + 1] = max(t['N_c'] * 1e-4, 1e-3)
    for _ in range(8):
        Cfix = B.whiteners(par, rs, RES, data, 'B', N_m0)
        r0 = B.residuals(par, rs, RES, data, 'B', N_m0, Cfix)
        Jm = np.zeros((r0.size, len(free)))
        for col, j in enumerate(free):
            h = steps[j]
            pp = par.copy(); pp[j] += h
            pm = par.copy(); pm[j] -= h
            Jm[:, col] = (B.residuals(pp, rs, RES, data, 'B', N_m0, Cfix)
                          - B.residuals(pm, rs, RES, data, 'B', N_m0, Cfix)) / (2 * h)
        A = Jm.T @ Jm
        d = np.linalg.solve(A + np.eye(len(free)) * 1e-12 * np.trace(A) / len(free), -Jm.T @ r0)
        par[free] += d
        if np.max(np.abs(d) / np.maximum(np.abs(par[free]), 1e-9)) < 1e-11:
            break
    Cfix = B.whiteners(par, rs, RES, data, 'B', N_m0)
    return par, chi2_at(par, data, Cfix)

rng = np.random.default_rng(B.SEED + 77)
for t_i in range(TOYS):
    data = [B.gen(r, RES, rng, t['N_m'], t['N_c'], t['k0'], t['k1'], B.A_TRUE[RES], B.S_TRUE[RES])
            for r, t in zip(rs, truth)]
    p0, st = par0_of(0.0)
    par, Cov, c2, nd = B.fit_joint(p0, rs, RES, data, 'B', N_m0, st)
    st2 = st.copy()
    st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov)))[:2], 1e-9)
    par, Cov, c2, nd = B.fit_joint(par, rs, RES, data, 'B', N_m0, st2)
    s_hat, sig_s = par[1], np.sqrt(Cov[1, 1])
    out = []
    for k in (-2, -1, 0, 1, 2):
        sfix = s_hat + k * DELTA
        pf, c = fit_with_s(par, data, sfix=sfix)
        out.append((k, c - c2, (sfix - B.S_TRUE[RES]) / sig_s))
    print('toy %d: s_hat %.5f sig %.3e | ' % (t_i, s_hat, sig_s)
          + ' '.join('k%+d dchi2 %7.2f (pull %+5.2f)' % o for o in out))
# -*- coding: utf-8 -*-
"""The toys' own covariance of (count, mean, variance, charge) against the layer's C4, per cell.

No fits here: draw many toys at the truth and compare the empirical covariance of the four numbers with
window_cov. A mismatch tells which row's noise model is wrong.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B
import bg_like as L

T = 4000
recs = B.load()
for res in ('Z', 'J'):
    print('==', res)
    for rec in recs[res]:
        f = rec['fit']
        m_m, v_m = B.MM[res] + B.A_TRUE[res], B.VM[res] * B.S_TRUE[res] ** 2
        N_mw = float(rec['fw'].sum()) * f['N_m']
        rng = np.random.default_rng(4242)
        rows = []
        for _ in range(T):
            d = B.gen(rec, res, rng, f['N_m'], f['N_c'], f['k0'], f['k1'], B.A_TRUE[res], B.S_TRUE[res])
            rows.append([d['n_tot'], d['mom'][0], d['mom'][1], d['mom'][2]])
        A = np.array(rows)
        E = np.cov(A, rowvar=False)
        C = L.window_cov(rec, N_mw, m_m, v_m, B.QM, f['k0'], f['k1'], m_res=B.MRES[res], q2_m=B.Q2)
        ratio = np.sqrt(np.diag(E) / np.diag(C))
        print('  %s%-3s ratio toy/sqrt(C) [count mean var charge] %.3f %.3f %.3f %.3f'
              % (res, rec['cell'], ratio[0], ratio[1], ratio[2], ratio[3]))
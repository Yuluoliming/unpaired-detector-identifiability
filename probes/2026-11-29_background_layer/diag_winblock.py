# -*- coding: utf-8 -*-
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B
import bg_like as L

recs = B.load()
for res in ('Z', 'J'):
    print('==', res)
    for rec in recs[res]:
        f = rec['fit']
        N_m, k0, k1 = f['N_m'], f['k0'], f['k1']
        m_m, v_m = B.MM[res] + B.A_TRUE[res], B.VM[res] * B.S_TRUE[res] ** 2
        N_mw = float(rec['fw'].sum()) * N_m
        p = L.predict(rec, N_mw, m_m, v_m, B.QM, k0, k1, m_res=B.MRES[res])
        m4e, q2 = L.mixture_moments(rec, N_mw, m_m, v_m, B.QM, k0, k1, m_res=B.MRES[res], q2_m=B.Q2)
        Cp = L.poisson_cov(p, m4e, q2)
        Cm = L.cov_moments(rec, N_mw, m_m, v_m, B.QM, k0, k1, m_res=B.MRES[res])
        Cj = L.window_cov(rec, N_mw, m_m, v_m, B.QM, k0, k1, m_res=B.MRES[res], q2_m=B.Q2)
        sd_p = np.sqrt(np.diag(Cp)); sd_m = np.sqrt(np.diag(Cp + np.pad(Cm, ((1, 0), (1, 0))))); sd_j = np.sqrt(np.diag(Cj))
        rho = Cj[0, 2] / (sd_j[0] * sd_j[2])
        print('  cell %-3s n %.3g | sd count p %.4g m %.4g j %.4g | sd var p %.4g m %.4g j %.4g | rho(count,var) %.3f'
              % (rec['cell'], p['n'], sd_p[0], sd_m[0], sd_j[0], sd_p[2], sd_m[2], sd_j[2], rho))
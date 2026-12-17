# -*- coding: utf-8 -*-
"""Where does the information on s come from, cell by cell? Print the three-number covariance and the
derivative of the predicted variance with respect to s, then the sigma_s implied by that row alone."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B
import bg_like as L

recs = B.load()
for res in ('Z', 'J'):
    rs = recs[res]
    print('==', res)
    tot = 0.0
    for rec in rs:
        f = rec['fit']
        N_m, N_c, k0, k1 = f['N_m'], f['N_c'], f['k0'], f['k1']
        a, s = B.A_TRUE[res], B.S_TRUE[res]
        m_m, v_m = B.MM[res] + a, B.VM[res] * s ** 2
        N_mw = float(rec['fw'].sum()) * N_m
        p = L.predict(rec, N_mw, m_m, v_m, B.QM, k0, k1, m_res=B.MRES[res])
        m4e, q2 = L.mixture_moments(rec, N_mw, m_m, v_m, B.QM, k0, k1, m_res=B.MRES[res], q2_m=B.Q2)
        C = L.poisson_cov(p, m4e, q2)
        Cm = L.cov_moments(rec, N_mw, m_m, v_m, B.QM, k0, k1, m_res=B.MRES[res])
        C3 = C[1:, 1:] + Cm
        sd = np.sqrt(np.diag(C3))
        h = 1e-4
        vp = L.predict(rec, N_mw, m_m, (s + h) ** 2 * B.VM[res], B.QM, k0, k1, m_res=B.MRES[res])['var']
        vm = L.predict(rec, N_mw, m_m, (s - h) ** 2 * B.VM[res], B.QM, k0, k1, m_res=B.MRES[res])['var']
        dv = (vp - vm) / (2 * h)
        sig_row = sd[1] / abs(dv)
        tot += 1.0 / sig_row ** 2
        print('  cell %-3s B/win %5.3f  var %.4g  sd(var) %.4g (poisson %.4g, template %.4g)  dvar/ds %.4g  sigma_s|row %.3e'
              % (rec['cell'], float(rec['B'][0]) / max(float(rec['dw'].sum()), 1.0), p['var'], sd[1],
                 np.sqrt(C[2, 2]), np.sqrt(max(Cm[1, 1], 0.0)), dv, sig_row))
    print('  joint from the var row alone: sigma_s %.4e' % (1.0 / np.sqrt(tot)))
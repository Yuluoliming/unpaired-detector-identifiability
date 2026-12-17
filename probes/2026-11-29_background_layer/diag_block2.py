# -*- coding: utf-8 -*-
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B
import bg_like as L

recs = B.load()
res = 'J'
rs = recs[res]
truth = [{'N_m': r['fit']['N_m'], 'N_c': r['fit']['N_c'], 'k0': r['fit']['k0'], 'k1': r['fit']['k1']} for r in rs]
N_m0 = [r['fit']['N_m'] for r in rs]
rec = rs[0]
f = rec['fit']
N_mw = float(rec['fw'].sum()) * f['N_m']
m_m, v_m = B.MM[res] + B.A_TRUE[res], B.VM[res] * B.S_TRUE[res] ** 2
p = L.predict(rec, N_mw, m_m, v_m, B.QM, f['k0'], f['k1'], m_res=B.MRES[res])
m4e, q2 = L.mixture_moments(rec, N_mw, m_m, v_m, B.QM, f['k0'], f['k1'], m_res=B.MRES[res], q2_m=B.Q2)
Cp = L.poisson_cov(p, m4e, q2)
Cm = L.cov_moments(rec, N_mw, m_m, v_m, B.QM, f['k0'], f['k1'], m_res=B.MRES[res])
Cj = L.window_cov(rec, N_mw, m_m, v_m, B.QM, f['k0'], f['k1'], m_res=B.MRES[res], q2_m=B.Q2)
sdt2 = p['n'] + float(np.maximum(f['k0'] + f['k1'] * rec['xw'], 0.0) ** 2 @ rec['sw'])
print('count var: joint %.6g  old sdt^2 %.6g  poisson n %.6g' % (Cj[0, 0], sdt2, Cp[0, 0]))
print('var row var: joint %.6g  old (p+Cm) %.6g' % (Cj[2, 2], Cp[2, 2] + Cm[1, 1]))
print('corr(count,var) %.4f  corr(count,mean) %.4f' % (Cj[0, 2] / np.sqrt(Cj[0, 0] * Cj[2, 2]), Cj[0, 1] / np.sqrt(Cj[0, 0] * Cj[1, 1])))

# the old treatment, expressed as a joint block whose count row is independent of the moments
Sep = np.zeros((4, 4))
Sep[0, 0] = sdt2
Sep[1:, 1:] = Cp[1:, 1:] + Cm

WJ = L.window_cov
def run(tag, W):
    L.window_cov = W
    rng = np.random.default_rng(7)
    out = []
    for _ in range(3):
        data = [B.gen(r, res, rng, t['N_m'], t['N_c'], t['k0'], t['k1'], B.A_TRUE[res], B.S_TRUE[res])
                for r, t in zip(rs, truth)]
        par0 = [0.0, 1.0]
        steps = [1e-5, 1e-5]
        for t in truth:
            par0 += [t['N_m'], t['N_c'], t['k0'], t['k1']]
            steps += [max(t['N_m'] * 1e-4, 1e-3), max(t['N_c'] * 1e-4, 1e-3), 1e-4, 1e-4]
        par, Cov, c2, nd = B.fit_joint(par0, rs, res, data, 'B', N_m0, np.array(steps))
        st2 = np.array(steps)
        st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov))[:2]), 1e-9)
        par, Cov, c2, nd = B.fit_joint(par, rs, res, data, 'B', N_m0, st2)
        out.append((par[1], np.sqrt(Cov[1, 1]), par[0], np.sqrt(Cov[0, 0]), c2 / nd))
    print(tag)
    for s, ss, a, sa, c in out:
        print('   s %.5f +- %.2e | a %+.2e +- %.2e | chi2/ndf %.3f' % (s, ss, a, sa, c))

run('joint block:', WJ)
run('separate (old):', lambda *a, **k: Sep)
L.window_cov = WJ
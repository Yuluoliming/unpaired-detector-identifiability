# -*- coding: utf-8 -*-
"""K8 follow-up: how much of the template count noise should the three numbers carry?

Mode B's fit already sees the window's total count (and the control bins), which pins the realized
template level k*S to Poisson accuracy.  So the k^2 S term in the moments' covariance may be counting
noise the rows have already absorbed, which would over-state sigma_s -- exactly the Z defect (pull 0.516).
The switch is a scale factor on cov_moments: 0 (none), 0.5, 1 (as recorded).  Same toys, mode B only."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B
import bg_like as L

RAW = L.cov_moments

def run(res, frac, T, seed):
    def scaled(rec, N_m, m_m, v_m, q_m, k0, k1, m_res=None):
        C = RAW(rec, N_m, m_m, v_m, q_m, k0, k1, m_res)
        return frac * C
    L.cov_moments = scaled
    rng = np.random.default_rng(seed)
    recs = B.load()
    rs = recs[res]
    truth = [{'N_m': r['fit']['N_m'], 'N_c': r['fit']['N_c'], 'k0': r['fit']['k0'], 'k1': r['fit']['k1']} for r in rs]
    N_m0 = [r['fit']['N_m'] for r in rs]
    aa, ss, sa, ssig, chi2, ndf = [], [], [], [], [], 0
    for _ in range(T):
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
        aa.append(par[0]); ss.append(par[1])
        sa.append(np.sqrt(max(Cov[0, 0], 0.0))); ssig.append(np.sqrt(max(Cov[1, 1], 0.0)))
        chi2.append(c2); ndf = nd
    aa, ss, sa, ssig = map(np.array, (aa, ss, sa, ssig))
    print('%-2s frac %.2f T=%d | a mean %+.2e pull %+.2f/%+.3f | s mean %.4f pull %+.2f/%+.3f | chi2/ndf %.3f'
          % (res, frac, T, aa.mean(), ((aa - B.A_TRUE[res]) / sa).mean(), ((aa - B.A_TRUE[res]) / sa).std(ddof=1),
             ss.mean(), ((ss - B.S_TRUE[res]) / ssig).mean(), ((ss - B.S_TRUE[res]) / ssig).std(ddof=1),
             np.sum(chi2) / (ndf * T)))
    print('   sd/sigma  a %.3f  s %.3f   (sd_s %.3e  median sig_s %.3e)'
          % (aa.std(ddof=1) / np.median(sa), ss.std(ddof=1) / np.median(ssig), ss.std(ddof=1), np.median(ssig)))

def main():
    T = int(os.environ.get('DIAG_T', '100'))
    seed = int(os.environ.get('DIAG_SEED', '20261130'))
    for res in os.environ.get('DIAG_RES', 'Z').split(','):
        for frac in (0.0, 0.5, 1.0):
            run(res.strip(), frac, T, seed)
    L.cov_moments = RAW

main()
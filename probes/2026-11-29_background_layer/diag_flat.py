# -*- coding: utf-8 -*-
"""Is Z's resolution scale identifiable in mode B, or does the fit simply stay near where it starts?

Same toys, two starting points for s: the truth, and the truth plus 3 of the Hessian's sigma. If the fit
returns to the truth from both, s is identifiable and the small scatter in K8 is real; if the fitted s
stays where it started, the chi2 is flat in s and the K8 pull width of 0.5 says nothing about the error.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B

RES = 'Z'
T = 60
recs = B.load()
rs = recs[RES]
truth = [{'N_m': r['fit']['N_m'], 'N_c': r['fit']['N_c'], 'k0': r['fit']['k0'], 'k1': r['fit']['k1']} for r in rs]
N_m0 = [r['fit']['N_m'] for r in rs]

def start(ds):
    par = [0.0, B.S_TRUE[RES] + ds]
    steps = [1e-5, 1e-5]
    for t in truth:
        par += [t['N_m'], t['N_c'], t['k0'], t['k1']]
        steps += [max(t['N_m'] * 1e-4, 1e-3), max(t['N_c'] * 1e-4, 1e-3), 1e-4, 1e-4]
    return np.array(par), np.array(steps)

rng = np.random.default_rng(B.SEED + 991)
toys = []
for _ in range(T):
    data = [B.gen(r, RES, rng, t['N_m'], t['N_c'], t['k0'], t['k1'], B.A_TRUE[RES], B.S_TRUE[RES])
            for r, t in zip(rs, truth)]
    toys.append(data)

for ds in (0.0, 0.0070):
    par0, steps = start(ds)
    sval, sig, chi = [], [], []
    for data in toys:
        par, Cov, c2, nd = B.fit_joint(par0, rs, RES, data, 'B', N_m0, steps)
        st2 = steps.copy()
        st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov)))[:2], 1e-9)
        par, Cov, c2, nd = B.fit_joint(par, rs, RES, data, 'B', N_m0, st2)
        sval.append(par[1]); sig.append(np.sqrt(Cov[1, 1])); chi.append(c2 / nd)
    sval = np.array(sval); sig = np.array(sig)
    print('start s = %.4f : mean fitted s %.5f  sd %.3e  median sigma %.3e  chi2/ndf %.3f  frac within 3e-3 of truth %.2f'
          % (B.S_TRUE[RES] + ds, sval.mean(), sval.std(ddof=1), np.median(sig), np.mean(chi),
             np.mean(np.abs(sval - B.S_TRUE[RES]) < 3e-3)))
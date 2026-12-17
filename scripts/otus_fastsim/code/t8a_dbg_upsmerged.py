# -*- coding: utf-8 -*-
"""Diagnostic: merged Upsilon fit behaviour (not a pre-registered result)."""
import numpy as np
from otus_fastsim.anchors import cells as cg, fit as F
from otus_fastsim.closure.chains import window_edges

def load(path, prefix=None):
    z = np.load(path)
    if prefix is not None:
        return {'gb': z[prefix + '__global_bin'], 'ei': z[prefix + '__event_index'],
                'w': z[prefix + '__weight']}
    return {'gb': z['global_bin'], 'ei': z['event_index'], 'w': z['weight']}

o = load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_ups1s.npz', 'ups')
sel = [c for c in range(20) if (c % 5) in (1, 2, 3)]
nb = window_edges('ups').size - 1
gb = o['gb']; cell = gb // nb; idx = gb - cell * nb
keep = np.isin(cell, np.asarray(sel, dtype=np.int64))
counts = np.zeros((cg.N_CELLS, nb)); s2 = np.zeros_like(counts)
np.add.at(counts, (cell[keep], idx[keep]), o['w'][keep])
np.add.at(s2, (cell[keep], idx[keep]), o['w'][keep] ** 2)
tot = counts.sum(0); vtot = s2.sum(0)
edges = window_edges('ups'); ctr = 0.5 * (edges[:-1] + edges[1:])
i = np.searchsorted(ctr, 9.4603)
print('bins near 9.4603:', [(round(ctr[j], 4), round(tot[j], 1)) for j in range(i - 3, i + 4)])
j = np.searchsorted(ctr, 8.56)
print('bins near 8.56:', [(round(ctr[k], 3), round(tot[k], 1)) for k in range(j - 2, j + 3)])
print('total 9.3-9.6:', round(tot[(ctr > 9.3) & (ctr < 9.6)].sum(), 1),
      ' total 8.5-8.7:', round(tot[(ctr > 8.5) & (ctr < 8.7)].sum(), 1))
alpha, n = 1.38183, 29.8538
m1, m2, m3 = F.MASSES['ups1s'], F.MASSES['ups2s'], F.MASSES['ups3s']

def profile_obj(mu, sig):
    def cb(mass, sgn):
        c = F.CrystalBall(alpha, n, mass)
        return c(ctr, mu + sgn * (mass - m1), sgn * sig)
    X = np.stack([cb(m1, 1.0), cb(m2, m2 / m1), cb(m3, m3 / m1),
                  np.ones_like(ctr), ctr - 9.46, (ctr - 9.46) ** 2], axis=1)
    good = vtot > 0
    W = 1.0 / vtot[good]
    A = X[good]
    coef, *_ = np.linalg.lstsq(A * np.sqrt(W)[:, None], tot[good] * np.sqrt(W), rcond=None)
    resid = tot[good] - A @ coef
    return float(np.sum(resid ** 2 * W)), coef

best = None
for mu in np.arange(9.30, 9.63, 0.02):
    for sig in [0.06, 0.08, 0.10, 0.12, 0.14, 0.16]:
        obj, _ = profile_obj(mu, sig)
        if best is None or obj < best[0]:
            best = (obj, mu, sig)
print('lin-profile grid best obj %.4e at mu %.3f sigma %.3f' % best)
for mu, sig in [(8.565, 0.0817), (9.46, 0.10), (9.46, 0.12)]:
    print('obj at mu %.3f sig %.3f = %.4e' % (mu, sig, profile_obj(mu, sig)[0]))
hi = [c for c in sel if (c % 5) in (2, 3)]
r = F.fit_upsilon_joint(counts.sum(0), alpha=alpha, n=n, sumw2=s2.sum(0))
print('joint(12): mu %.4f sig %.4f chi2ndf %.2f obj %.4e' % (r.params[3], r.params[4], r.chi2_ndf, r.objective))
r2 = F.profile_start_upsilon(counts.sum(0), alpha, n, sumw2=s2.sum(0), tag='ups')
print('profile(12): mu %.4f sig %.4f chi2ndf %.2f obj %.4e' % (r2.params[3], r2.params[4], r2.chi2_ndf, r2.objective))

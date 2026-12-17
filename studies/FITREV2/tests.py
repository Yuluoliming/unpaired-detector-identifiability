import numpy as np, sys
from fitrev import *
st, d, cells = load(); prior = np.asarray(d['prior'], float)
res = []
def rep(n, ok, msg=''):
    res.append(bool(ok)); print(n, 'PASS' if ok else 'FAIL', msg)
rng = np.random.default_rng(1)
# T1 brute force
c = dict(cells[0]); nb = 7
c['xw'] = np.linspace(-1, 1, nb); c['sw'] = rng.integers(3, 9, nb).astype(float)
c['mu_b'] = rng.normal(0, .3, nb); c['v_b'] = np.zeros(nb); c['q_b'] = rng.choice([-1., 1.], nb)
c['m_res'] = 5.0; c['base4'] = np.array([.9, 5.1, .04, .2]); c['der'] = np.zeros((12, 4)); c['der'][2] = [.01, .02, .003, .05]
th = np.zeros(12); th[2] = 0.7; Nm = 300.0; k0, k1 = 2.0, 0.5
# integer-valued entries: background entries replicate each bin count*(k) times is non-integer; use weights
fw = .9 + .007; mm = 5.1 + .014; vm = .04 + .0021; qm = .2 + .035
Nw = fw * Nm
# signal: two-point set with exact mean, var (unbiased not required since weights treated as mass; use many points)
ws = (k0 + k1 * c['xw']) * c['sw']; mb = c['mu_b'] + 5.0
# signal entries: points mm +- sqrt(vm) equal weight; background entries: each bin single point mb with weight ws
vals = np.concatenate([[mm - np.sqrt(vm), mm + np.sqrt(vm)], mb]); w = np.concatenate([[Nw / 2, Nw / 2], ws])
qs = np.concatenate([[qm, qm], c['q_b']])
n = w.sum(); mean = (w * vals).sum() / n; var = (w * (vals - mean) ** 2).sum() / (n - 1); ch = (w * qs).sum() / n
p = window_pred(c, th, Nm, k0, k1)
rep('T1', np.allclose(p, [n, mean, var, ch], rtol=1e-12, atol=0), str(p - [n, mean, var, ch]))
# T2
cs = np.array([1e-5, 1., 1e4]) ; A = rng.normal(size=(30, 3)) * cs; b = rng.normal(size=30)
rl = lambda x: A @ x - b
x, it, mv = gn(rl, np.zeros(3), np.ones(3), 1e-3, maxit=1)
xs = np.linalg.lstsq(A, b, rcond=None)[0]
ok1 = np.max(np.abs(x - xs) / np.sqrt(np.diag(np.linalg.inv(A.T @ A)))) < 1e-6  # (step in units of the solution's own sd; elementwise rtol 1e-8 is below cond*eps at cond~1e9)
M = A.T @ A; inv = np.linalg.inv(M); si = scaled_inverse(M)
ok2 = np.max(np.abs(si / inv - 1)) < 1e-8
rep('T2', ok1 and ok2, 'relerr %g, step/sd %g, %g' % (np.max(np.abs(x / xs - 1)), np.max(np.abs(x - xs) / np.sqrt(np.diag(inv))), np.max(np.abs(si / inv - 1))))
# T3
x0 = np.asarray(d['x0'], float); rN = make_resid(st, d, cells, 'P2', 'N')
J = jac(rN, x0, prior); r0 = rN(x0)
c0 = cells[0]; nc = len(c0['xc']); o = c0['off']
Nm_, Nc_, k0_, k1_ = x0[o:o + 4]; kv = k0_ + k1_ * c0['xc']
sdN = np.sqrt(np.maximum(c0['dc'], 1) + np.maximum(kv, 0) ** 2 * c0['sc']); pred = c0['fc'] * Nc_ + kv * c0['sc']
# control N wrt Nc and k1: row = (dc-pred)/sd, d/dNc = -fc/sd ; d/dk1 = -xc*sc/sd - (dc-pred)/sd^2 * dsd/dk1, dsd/dk1 = kv*xc*sc/sd (kv>0)
dN = -c0['fc'] / sdN
dk1 = -c0['xc'] * c0['sc'] / sdN - (c0['dc'] - pred) / sdN ** 2 * (np.maximum(kv, 0) * c0['xc'] * c0['sc'] / sdN)
e1 = np.max(np.abs(J[:nc, o + 1] - dN) / np.abs(dN)); e2 = np.max(np.abs(J[:nc, o + 3] - dk1) / (np.abs(dk1) + 1e-30))
# control F
sdl = [sd_F(c, x0) for c in cells]; rF = make_resid(st, d, cells, 'P2', 'F', sdl); JF = jac(rF, x0, prior)
sdF0 = sdl[0]; e3 = np.max(np.abs(JF[:nc, o + 3] - (-c0['xc'] * c0['sc'] / sdF0)) / np.abs(c0['xc'] * c0['sc'] / sdF0 + 1e-300))
# tail row index: Z cell0: nc + 4 -> row nc+4 ; d/dNm = -1/den, d/dNc = +1/den
den = max(st['tail_sigma'] * c0['N_m0'], 1); rt = nc + 4
e4 = max(abs(J[rt, o + 1] - 1 / den), abs(J[rt, o] + 1 / den)) * den
# prior row: Z block prior rows start after all 5 cells
npz = sum(len(c['xc']) + 5 for c in cells[:5]); e5 = max(abs(J[npz + k, k] - 1 / prior[k]) * prior[k] for k in range(12))
# yield row cell0 wrt its Nm: L=sum Nm; row=(Nm/(L M)-1)/sd ; d/dNm0 = (1/(L M) - Nm/(L^2 M))/sd
Ls = sum(x0[c['off']] for c in cells[:5]); iy = npz + 12
dy = (1 / (Ls * c0['M']) - x0[o] / (Ls ** 2 * c0['M'])) / st['sig_delta']['Z']
e6 = abs(J[iy, o] - dy) / abs(dy)
# window: d(row)/d(theta_k) = solve(Lh, -dder_k*(fw*Nm.. ) ) check via mean row numerically at wholly different step
th = x0[:12]; wr0 = slice(nc, nc + 4)
k = 2; hh = 1e-6 * prior[k]; 
def w(thv): return solve_triangular(c0['Lh'], c0['data4'] - window_pred(c0, thv, Nm_, k0_, k1_), lower=True)
tp = th.copy(); tm = th.copy(); tp[k] += hh; tm[k] -= hh
anw = (w(tp) - w(tm)) / (2 * hh)
e7 = np.max(np.abs(J[wr0, k] - anw) / (np.abs(anw) + 1e-30))
rep('T3', max(e1, e2, e3, e4, e5, e6, e7) < 1e-4, 'ctrlN Nc %.2e k1 %.2e ctrlF k1 %.2e tail %.2e prior %.2e yield %.2e window %.2e' % (e1, e2, e3, e4, e5, e6, e7))
# T4
rP1 = make_resid(st, d, cells, 'P1', 'N'); xt = np.asarray(d['x_test'], float)
c2a = np.sum(r0 ** 2) - np.sum(rP1(x0) ** 2)
rep('T4a rows', len(r0) == 572 and len(rP1(x0)) == 560, '%d %d' % (len(r0), len(rP1(x0))))
rep('T4b J start 192', 192 == sum(len(c['xc']) + 5 for c in cells[:5]) + 12 + 5)
rep('T4c Lh lower', all(np.allclose(np.triu(c['Lh'], 1), 0) for c in cells))
rep('T4d chi2 diff', abs(c2a - np.sum((x0[:12] / prior) ** 2)) < 1e-9 * max(1, c2a), '%g %g' % (c2a, np.sum((x0[:12] / prior) ** 2)))
# T5
x5 = x0.copy()
for i, c in enumerate(cells[:5]): x5[c['off']] *= 1.7
yr = lambda x: rN(x)[npz + 12:npz + 17]
rep('T5', np.allclose(yr(x0), yr(x5), rtol=1e-12, atol=1e-12), str(np.max(np.abs(yr(x0) - yr(x5)))))
print('KNOWN_ANSWERS %d/%d' % (sum(res), len(res)))

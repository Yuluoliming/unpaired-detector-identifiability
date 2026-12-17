import numpy as np, json, os
from scipy.linalg import solve_triangular
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'payload')

def load(path=None):
    path = path or P
    st = json.load(open(os.path.join(path, 'start.json')))
    d = np.load(os.path.join(path, 'fit_inputs.npz'))
    cells = []
    for ri, res in enumerate(st['resonances']):
        for ci, c in enumerate(st['cells'][res]):
            g = lambda n: np.asarray(d['%s_%d_%s' % (res, c, n)], float)
            cells.append(dict(res=res, ri=ri, ci=ci, cell=c, xc=g('xc'), dc=g('dc'), fc=g('fc'), sc=g('sc'),
                              xw=g('xw'), sw=g('sw'), mu_b=g('mu_b'), v_b=g('v_b'), q_b=g('q_b'),
                              data4=g('data4'), base4=g('base4'), der=g('der'), S=float(g('S')),
                              N_m0=float(g('N_m0')), Lh=g('Lh'), m_res=st['m_res'][res]))
    for res in st['resonances']:
        cs = [c for c in cells if c['res'] == res]
        tot = sum(c['S'] for c in cs)
        for c in cs: c['M'] = c['S'] / tot
    for i, c in enumerate(cells):
        c['off'] = 12 + 4 * i
    return st, d, cells

def window_pred(c, theta, Nm, k0, k1):
    fw0, m0, v0, q0 = c['base4']
    fw = fw0 + c['der'][:, 0] @ theta; m_m = m0 + c['der'][:, 1] @ theta
    v_m = v0 + c['der'][:, 2] @ theta; q_m = q0 + c['der'][:, 3] @ theta
    Nw = fw * Nm
    ws = (k0 + k1 * c['xw']) * c['sw']; mb = c['mu_b'] + c['m_res']
    B = ws.sum(); M1 = (ws * mb).sum(); M2 = (ws * (c['v_b'] + mb ** 2)).sum(); Q = (ws * c['q_b']).sum()
    n = Nw + B; bm = M1 / B; vsum = M2 - M1 ** 2 / B
    mean = (Nw * m_m + M1) / n
    var = (Nw * (v_m + (m_m - mean) ** 2) + vsum + B * (bm - mean) ** 2) / (n - 1)
    ch = (Nw * q_m + Q) / n
    return np.array([n, mean, var, ch])

def sd_F(c, x):
    Nc, k0, k1 = x[c['off'] + 1:c['off'] + 4]
    kv = k0 + k1 * c['xc']
    mu = np.maximum(c['fc'] * Nc + kv * c['sc'], 0)
    return np.sqrt(np.maximum(mu, 1) + np.maximum(kv, 0) ** 2 * c['sc'])

def make_resid(st, d, cells, cfg, metric, sdF=None):
    prior = np.asarray(d['prior'], float); ta = st['tail_sigma']
    def r(x):
        theta = x[:12]; out = []
        for ri, res in enumerate(st['resonances']):
            cs = [c for c in cells if c['res'] == res]
            for c in cs:
                Nm, Nc, k0, k1 = x[c['off']:c['off'] + 4]
                kv = k0 + k1 * c['xc']
                pred = c['fc'] * Nc + kv * c['sc']
                if metric == 'N':
                    sd = np.sqrt(np.maximum(c['dc'], 1) + np.maximum(kv, 0) ** 2 * c['sc'])
                else:
                    sd = sdF[cells.index(c)]
                out.append((c['dc'] - pred) / sd)
                d4 = c['data4'] - window_pred(c, theta, Nm, k0, k1)
                out.append(solve_triangular(c['Lh'], d4, lower=True))
                out.append(np.array([(Nc - Nm) / max(ta * c['N_m0'], 1)]))
            if cfg == 'P2' or ri == 0:
                out.append(theta / prior)
            L = sum(x[c['off']] for c in cs)
            out.append(np.array([(x[c['off']] / (L * c['M']) - 1) / st['sig_delta'][res] for c in cs]))
        return np.concatenate(out)
    return r

def steps(x):
    h = np.empty(64)
    return h

def jac(r, x, prior):
    n = len(x); cols = []
    for j in range(n):
        if j < 12: h = 1e-3 * prior[j]
        else:
            t = (j - 12) % 4; v = abs(x[j])
            h = [1e-4 * max(v, 1), 1e-4 * max(v, 1), 1e-4 * max(abs(x[j]), 1e-3), 1e-4 * max(abs(x[j]), 1e-4)][t]
        xp = x.copy(); xm = x.copy(); xp[j] += h; xm[j] -= h
        cols.append((r(xp) - r(xm)) / (2 * h))
    return np.array(cols).T

def scaled_inverse(A):
    s = np.sqrt(np.diag(A)); Bm = A / np.outer(s, s)
    return np.linalg.pinv(Bm, rcond=1e-12) / np.outer(s, s)

def gn(r, x, prior, tol, maxit=40):
    moves = []
    for it in range(maxit):
        r0 = r(x); J = jac(r, x, prior)
        dd = np.linalg.lstsq(J, -r0, rcond=None)[0]
        cov = scaled_inverse(J.T @ J)
        x = x + dd
        mv = np.max(np.abs(dd) / np.sqrt(np.diag(cov)))
        moves.append(mv)
        if mv < tol: break
    return x, len(moves), moves

def two_pass(st, d, cells, cfg, tol, x0):
    prior = np.asarray(d['prior'], float)
    rN = make_resid(st, d, cells, cfg, 'N')
    x1, i1, m1 = gn(rN, x0, prior, tol)
    chi1 = float(np.sum(rN(x1) ** 2))
    sdl = [sd_F(c, x1) for c in cells]
    rF = make_resid(st, d, cells, cfg, 'F', sdl)
    x2, i2, m2 = gn(rF, x1, prior, tol)
    chi2 = float(np.sum(rF(x2) ** 2))
    J2 = jac(rF, x2, prior); cov = scaled_inverse(J2.T @ J2)
    return dict(x1=x1, x2=x2, chi2=np.array([chi1, chi2]), iters=np.array([i1, i2], float),
                sd=np.concatenate(sdl), r2=rF(x2), sigma=np.sqrt(np.diag(cov)), cov_theta=cov[:12, :12],
                moves=(m1, m2))

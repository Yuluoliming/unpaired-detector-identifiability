"""FGREV2: fine-grid solve, written from SPEC.md only.  CPU, float64."""
import os, sys, json, time, ctypes
import numpy as np
from scipy.special import expit
import scipy.sparse as sp

PI = np.pi
MMU = 0.1056583745
KB = 0.011392
NU = 9312
NBIN = 9216
EDGE = 0.025
KEYS = ['r_p', 'r_n', 'c_p', 'c_n', 'gpt_p', 'gpt_n', 'ptd_p', 'ptd_n', 'er_p', 'er_n',
        'pg_p', 'pg_n', 'cdphi', 'grp_p', 'grp_n', 'cell_p', 'cell_n', 'lever_cm_p',
        'lever_cm_n', 'f_pair', 'iep', 'ien', 'w']


# ---------------------------------------------------------------- memory
class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_mb():
    try:
        pmc = _PMC(); pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
        k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2 ** 20
    except Exception:
        return float('nan')


# ---------------------------------------------------------------- pair data
_cache = {}


def blockdata(base, blk):
    k = (base, blk)
    if k not in _cache:
        _cache[k] = {n: np.load(os.path.join(base, blk, n + '.npy'), mmap_mode='r') for n in KEYS}
    return _cache[k]


def npairs(base, blk):
    return blockdata(base, blk)['w'].shape[0]


def getslice(base, blk, a, b):
    d = blockdata(base, blk)
    return {n: np.array(d[n][a:b]) for n in KEYS}


def subset(A, sel):
    return {n: v[sel] for n, v in A.items()}


def wrap(a):
    return np.mod(a + PI, 2 * PI) - PI


def fields(spec, A, k):
    if spec[0] == 'x':
        x = spec[1]
        cell = A['cell_' + k].astype(np.int64)
        e = cell // 96
        return x[cell], x[4608 + cell], x[9216 + e], x[9264 + e]
    if spec[0] == 'layer':
        g = np.clip(A['grp_' + k].astype(np.int64), 0, 3)
        P = spec[1]
        return P['a'][g], P['d'][g], P['kappa'][g], P['eps'][g]
    z = np.zeros(len(A['r_' + k]))
    return z, z, z, z


def chain(A, spec, deriv=False, mass=True):
    """spec: ('none',) | ('x', x) | ('layer', {a,d,kappa,eps}).  Returns dict."""
    nox = spec[0] == 'none'
    q = {'p': 1.0, 'n': -1.0}
    pT, rho, lev, rp, corr = {}, {}, {}, {}, {}
    for k in 'pn':
        r = A['r_' + k]; c = A['c_' + k]; gpt = A['gpt_' + k]; ptd = A['ptd_' + k]
        corr[k] = A['grp_' + k] < 4
        if nox:
            rp[k] = r
            rho[k] = r - c
        else:
            E, O, K, L = fields(spec, A, k)
            rpc = c + (1 + K) * (r - c) + E + q[k] * (ptd / 45.0) * O - L / ptd
            rp[k] = np.where(corr[k], rpc, r)
            rho[k] = np.where(corr[k], (r - c) * (1 + K), r - c)
        pT[k] = gpt / (1 + rp[k])
        lev[k] = KB * A['lever_cm_' + k] / gpt
    dphi_p = lev['p'] * rho['p']
    dphi_n = -lev['n'] * rho['n']
    out = {'dphi_p': dphi_p, 'dphi_n': dphi_n}
    if not mass:
        return out
    dl = dphi_n - dphi_p
    dgen = wrap(A['pg_n'] - A['pg_p'])
    sgn = np.where(dgen >= 0, 1.0, -1.0)
    drec = sgn * np.arccos(np.clip(A['cdphi'], -1, 1))
    a0 = dgen + A['f_pair'] * (drec - dgen)
    cosD = np.cos(a0) * np.cos(dl) - np.sin(a0) * np.sin(dl)
    ch = {k: np.cosh(A['er_' + k]) for k in 'pn'}
    sh = {k: np.sinh(A['er_' + k]) for k in 'pn'}
    En = {k: np.sqrt((pT[k] * ch[k]) ** 2 + MMU ** 2) for k in 'pn'}
    X = cosD + sh['p'] * sh['n']
    m2 = 2 * MMU ** 2 + 2 * (En['p'] * En['n'] - pT['p'] * pT['n'] * X)
    m = np.sqrt(np.maximum(m2, 0.0))
    out['m'] = m
    if deriv:
        dm2 = {'p': 2 * ((pT['p'] * ch['p'] ** 2 / En['p']) * En['n'] - pT['n'] * X),
               'n': 2 * ((pT['n'] * ch['n'] ** 2 / En['n']) * En['p'] - pT['p'] * X)}
        dm2dl = 2 * pT['p'] * pT['n'] * np.sin(a0 + dl)
        inv = np.where(m2 > 0, 0.5 / np.where(m > 0, m, 1.0), 0.0)
        dmdl = dm2dl * inv
        dms = []
        for k in 'pn':
            cm = corr[k].astype(np.float64)
            dpT = dm2[k] * inv * (-pT[k] / (1 + rp[k]))
            dE = dpT * cm
            dO = dE * q[k] * A['ptd_' + k] / 45.0
            dL = -dE / A['ptd_' + k]
            rc = A['r_' + k] - A['c_' + k]
            dK = dE * rc + dmdl * (-lev[k] * rc) * cm
            dms += [dE, dO, dK, dL]
        out['dm'] = dms
    return out


def jb_of(phi):
    return np.clip(np.floor((phi + PI) / (PI / 6)), 0, 11).astype(np.int64)


def rows_from(A, ch):
    pp = wrap(A['pg_p'] + ch['dphi_p'])
    pn = wrap(A['pg_n'] + ch['dphi_n'])
    return ((A['iep'].astype(np.int64) * 12 + jb_of(pp)) * 8 + A['ien'].astype(np.int64)) * 12 + jb_of(pn)


def soft_fn(m, lo, hi, tau):
    s1 = expit((m - lo) / tau)
    s2 = expit((hi - m) / tau)
    soft = s1 * s2
    return soft, soft * (s2 - s1) / tau


# ---------------------------------------------------------------- worker tasks
def task_rows(args):
    base, blk, a, b, spec, lever_zero = args
    SL = 200000
    res = []
    for s in range(a, b, SL):
        e = min(b, s + SL)
        A = getslice(base, blk, s, e)
        if lever_zero:
            A['lever_cm_p'] = np.zeros_like(A['lever_cm_p']); A['lever_cm_n'] = np.zeros_like(A['lever_cm_n'])
        ch = chain(A, spec, mass=False)
        res.append(rows_from(A, ch).astype(np.int16))
    return np.concatenate(res), peak_mb()


def task_nox(args):
    """per-row sums of w soft and (w soft)^2 with mass 'no x' and frozen window, rows given."""
    base, blk, a, b, rows, lo, hi, tau = args
    SL = 200000
    S0 = np.zeros(NBIN); S2 = np.zeros(NBIN)
    for s in range(a, b, SL):
        e = min(b, s + SL)
        A = getslice(base, blk, s, e)
        ch = chain(A, ('none',))
        soft, _ = soft_fn(ch['m'], lo, hi, tau)
        ws = A['w'] * soft
        r = rows[s - a:e - a].astype(np.int64)
        S0 += np.bincount(r, ws, NBIN); S2 += np.bincount(r, ws * ws, NBIN)
    return S0, S2, peak_mb()


def task_stats(args):
    """sums at a field spec.  T: tables.  rows: pass-2 row of each pair of the chunk."""
    base, blk, a, b, rows, T, spec, deriv = args
    SL = 200000
    nrow, G = T['nrow'], T['G']
    m0 = T['m0']
    out = {'s0': np.zeros(nrow), 's1': np.zeros(nrow), 'R2': np.zeros(nrow), 'R3': np.zeros(nrow),
           'R4': np.zeros(nrow), 'Gs': np.zeros((6, G)), 'Bn': np.zeros((2, G)), 'nsel': 0}
    tot = None
    for s in range(a, b, SL):
        e = min(b, s + SL)
        r = rows[s - a:e - a].astype(np.int64)
        pos = T['rowpos'][r]
        sel = pos >= 0
        if not sel.any():
            continue
        A = subset(getslice(base, blk, s, e), sel)
        pos = pos[sel]; g = T['rowg'][r[sel]]
        out['nsel'] += int(sel.sum())
        ch = chain(A, spec, deriv=deriv)
        m = ch['m']; x = m - m0; w = A['w']
        soft, dsoft = soft_fn(m, T['lo'], T['hi'], T['tau'])
        ws = w * soft
        out['s0'] += np.bincount(pos, ws, nrow); out['s1'] += np.bincount(pos, ws * x, nrow)
        w2 = ws * ws
        out['R2'] += np.bincount(pos, w2, nrow); out['R3'] += np.bincount(pos, w2 * x, nrow)
        out['R4'] += np.bincount(pos, w2 * x * x, nrow)
        glo, ghi, gtau = T['glo'][g], T['ghi'][g], T['gtau'][g]
        sg, dsg = soft_fn(m, glo, ghi, gtau)
        wg = w * sg
        xp = np.ones_like(x)
        for k in range(5):
            out['Gs'][k] += np.bincount(g, wg * xp, G)
            xp = xp * x
        out['Gs'][5] += np.bincount(g, wg * wg, G)
        if T['isJ']:
            lo_b = (x >= -0.26) & (x < -0.17)
            hi_b = (x >= 0.17) & (x < 0.26)
            out['Bn'][0] += np.bincount(g, w * lo_b, G); out['Bn'][1] += np.bincount(g, w * hi_b, G)
        if deriv:
            coefs = [w * (dsoft * x + soft), w * dsoft, w * dsg, w * (dsg * x + sg),
                     w * (dsg * x * x + 2 * sg * x)]
            trow = [pos, nrow + pos, 2 * nrow + g, 2 * nrow + G + g, 2 * nrow + 2 * G + g]
            cp = A['cell_p'].astype(np.int64); cn = A['cell_n'].astype(np.int64)
            cols = [cp, 4608 + cp, 9216 + cp // 96, 9264 + cp // 96,
                    cn, 4608 + cn, 9216 + cn // 96, 9264 + cn // 96]
            corrp = A['grp_p'] < 4; corrn = A['grp_n'] < 4
            R, C, V = [], [], []
            for j in range(8):
                cm = corrp if j < 4 else corrn
                dmj = ch['dm'][j][cm]
                cj = cols[j][cm]
                for t in range(5):
                    R.append(trow[t][cm].astype(np.int32)); C.append(cj.astype(np.int32)); V.append(coefs[t][cm] * dmj)
            Mx = sp.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                               shape=(2 * nrow + 3 * G, NU)).tocsr()
            tot = Mx if tot is None else tot + Mx
    out['T'] = tot
    out['peak'] = peak_mb()
    return out


# ---------------------------------------------------------------- pool helper
_pool = None


def get_pool(n=4):
    global _pool
    if _pool is None:
        import multiprocessing as mp
        _pool = mp.get_context('spawn').Pool(n)
    return _pool


def chunks(N, nch):
    edges = np.linspace(0, N, nch + 1).astype(np.int64)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(nch) if edges[i + 1] > edges[i]]


NCH = 16

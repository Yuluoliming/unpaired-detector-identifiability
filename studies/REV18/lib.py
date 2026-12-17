import sys, json, glob, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
OUT = ROOT + r"\studies\REV18"
KIT = r"D:\otus_program_data\weights_background_review_kit\z"
GEN = r"D:\otus_program_data\ZTG1-r"
MMU = 0.1056583745


# ---------- bins ----------
def cbin(v, edges):
    """clipped bin: (number of edges <= v) - 1, clipped to 0..n-1"""
    e = np.asarray(edges, dtype=np.float64)
    b = np.searchsorted(e, np.asarray(v, dtype=np.float64), side="right") - 1
    return np.clip(b, 0, len(e) - 2)


T_PT = np.array([0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 65, 80, 100, 150, 1e9], float)
T_Y = np.array([0, .4, .8, 1.2, 1.6, 2.0, 2.4], float)
U_SOFT = np.array([3.5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40, 50, 1e9], float)
U_HARD = np.array([3.5, 20, 25, 30, 35, 40, 45, 50, 60, 80, 1e9], float)
NPT, NY, NS, NH = 17, 6, 15, 10
FREE = np.zeros((NS, NH), bool)
FREE[U_SOFT[:-1] < 30, :] = True   # lower edge of softer bin < 30

# ---------- cell rule (my own code) ----------
ETA_E = np.array([0, .6, 1.2, 1.8, 2.4])
PTM_E = np.array([3.5, 5, 8, 15, 40, 200])


def cell_of(pt1, eta1, pt2, eta2):
    pt1, eta1, pt2, eta2 = [np.asarray(a, dtype=np.float64) for a in (pt1, eta1, pt2, eta2)]
    ptm = 0.5 * (pt1 + pt2)
    etm = 0.5 * (np.abs(eta1) + np.abs(eta2))
    ok = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4)
    ok &= (ptm >= PTM_E[0]) & (ptm < PTM_E[-1]) & (etm >= ETA_E[0]) & (etm < ETA_E[-1])
    ie = np.searchsorted(ETA_E, etm, side="right") - 1
    ip = np.searchsorted(PTM_E, ptm, side="right") - 1
    return np.where(ok, ie * 5 + ip, -1)


# ---------- angles ----------
def _unit(v):
    n = np.sqrt((v * v).sum(axis=1, keepdims=True))
    return np.where(n > 0, v / np.where(n > 0, n, 1.0), 0.0)


def _boost(e, p, b):
    """boost of (e, p) with velocity -b : p' = p + ((g-1)/b2 (b.p) - g e) b"""
    b2 = (b * b).sum(axis=1)
    g = 1.0 / np.sqrt(1.0 - b2)
    gm = np.where(b2 > 0, (g - 1.0) / np.where(b2 > 0, b2, 1.0), 0.0)
    bp = (b * p).sum(axis=1)
    return p + ((gm * bp - g * e)[:, None]) * b


def angles(ptm, etam, phim, ptp, etap, phip, mass=MMU):
    ptm, etam, phim, ptp, etap, phip = [np.asarray(a, dtype=np.float64) for a in (ptm, etam, phim, ptp, etap, phip)]

    def p3(pt, eta, phi):
        return np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], axis=1)

    pm = p3(ptm, etam, phim)
    pp = p3(ptp, etap, phip)
    em = np.sqrt((pm * pm).sum(1) + mass ** 2)
    ep = np.sqrt((pp * pp).sum(1) + mass ** 2)
    P = pm + pp
    E = em + ep
    s = np.where(P[:, 2] >= 0, 1.0, -1.0)
    b = P / E[:, None]
    one = np.ones(len(E))
    zero = np.zeros(len(E))
    a1 = _unit(_boost(one, np.stack([zero, zero, s], 1), b))
    a2 = _unit(_boost(one, np.stack([zero, zero, -s], 1), b))
    l = _unit(_boost(em, pm, b))
    z = _unit(a1 - a2)
    x = _unit(-(a1 + a2))
    y = np.cross(z, x)
    c = (l * z).sum(1)
    phi = np.arctan2((l * y).sum(1), (l * x).sum(1))
    return c, phi


def hfun(c, phi):
    st2 = np.maximum(1 - c * c, 0.0)
    st = np.sqrt(st2)
    s2t = 2 * st * c
    return np.stack([(1 - 3 * c * c) / 2, s2t * np.cos(phi), st2 * np.cos(2 * phi) / 2, st * np.cos(phi),
                     c, st2 * np.sin(2 * phi), s2t * np.sin(phi), st * np.sin(phi)], axis=1)


def estimators(c, phi):
    st2 = np.maximum(1 - c * c, 0.0)
    st = np.sqrt(st2)
    s2t = 2 * st * c
    return np.stack([4 - 10 * c * c, 5 * s2t * np.cos(phi), 10 * st2 * np.cos(2 * phi), 4 * st * np.cos(phi),
                     4 * c, 5 * st2 * np.sin(2 * phi), 5 * s2t * np.sin(phi), 4 * st * np.sin(phi)], axis=1)


def fval(c, phi, coef):
    """f = (1+c^2) + sum A_i h_i ; coef shape (n,8) or (8,)"""
    return (1 + c * c) + (hfun(c, phi) * coef).sum(1)


# ---------- measured coefficients ----------
def load_meas():
    j = json.load(open(KIT + r"\coefficients_atlas.json"))
    ybins = np.array(j["y_bins"], float)
    ptedges = np.array(j["pt_edges"], float)
    M = np.stack([np.array(j["A%d" % i]["value"], float) for i in range(8)], axis=-1)  # [y, pt, 8]
    return ybins, ptedges, M


def angular_bin(bosspt, bossy, ybins, ptedges):
    """returns flat bin index iy*23+ipt, or -1"""
    ipt = cbin(bosspt, ptedges)
    ay = np.abs(bossy)
    iy = np.full(ay.shape, -1)
    for k, (lo, hi) in enumerate(ybins):
        iy[(ay >= lo) & (ay < hi)] = k
    return np.where(iy >= 0, iy * (len(ptedges) - 1) + ipt, -1)


def arow(c, phi, binidx, own_flat, meas_flat):
    """own_flat, meas_flat shape (nbins,8); NaN own -> A=1"""
    A = np.ones(len(c))
    ok = binidx >= 0
    ok[ok] = ~np.isnan(own_flat[binidx[ok], 0])
    bi = binidx[ok]
    fm = fval(c[ok], phi[ok], meas_flat[bi])
    fo = fval(c[ok], phi[ok], own_flat[bi])
    A[ok] = np.clip(fm / np.maximum(fo, 1e-3), 0.2, 5.0)
    return A


# ---------- table machinery ----------
def trow(gx, j0, f, xc, t):
    out = np.empty(len(gx))
    for j in range(NY - 1):
        m = j0 == j
        if not m.any():
            continue
        a = np.interp(gx[m], xc[:, j], t[:, j])
        b = np.interp(gx[m], xc[:, j + 1], t[:, j + 1])
        out[m] = a * (1 - f[m]) + b * f[m]
    return out


def nodes(ptd, absyd, Ad):
    tb = cbin(ptd, T_PT)
    yb = cbin(absyd, T_Y)
    flat = tb * NY + yb
    wsum = np.bincount(flat, weights=Ad, minlength=NPT * NY)
    xs = np.bincount(flat, weights=Ad * np.log1p(ptd), minlength=NPT * NY)
    fb = np.log1p(np.sqrt(np.maximum(T_PT[:-1], 0.5) * np.minimum(T_PT[1:], 300.0)))
    xc = np.where(wsum > 0, xs / np.where(wsum > 0, wsum, 1), np.repeat(fb[:, None], NY, 1).ravel()).reshape(NPT, NY)
    wy = np.bincount(yb, weights=Ad, minlength=NY)
    ys = np.bincount(yb, weights=Ad * absyd, minlength=NY)
    yc = np.where(wy > 0, ys / np.where(wy > 0, wy, 1), 0.5 * (T_Y[:-1] + T_Y[1:]))
    return xc, yc


def jf(gy, yc):
    j0 = np.clip((yc[None, :] <= gy[:, None]).sum(1) - 1, 0, NY - 2)
    f = np.clip((gy - yc[j0]) / (yc[j0 + 1] - yc[j0]), 0, 1)
    return j0, f


def closure(tT, vT, hm, tU, vU, hu):
    out = []
    nb = []
    for tab, var, mod, ax in ((tT, vT, hm, 1), (tT, vT, hm, 0), (tU, vU, hu, 1), (tU, vU, hu, 0)):
        s = tab.sum() / mod.sum()
        x = tab.sum(axis=ax)
        y = (mod * s).sum(axis=ax)
        v = var.sum(axis=ax)
        m = x > 50
        out.append(((x - y)[m] ** 2 / np.maximum(v[m], 1)).sum())
        nb.append(int(m.sum()))
    return np.array(out), nb


def run_fit(A, gx, gy, gu, idx, ptd, absyd, lo, hi, tT, vT, tU, vU, nround=20, log=None):
    """A,gx,gy,gu per row (gu flat softbin*10+hardbin); idx.. per pair-draw."""
    Ad = A[idx]
    xc, yc = nodes(ptd, absyd, Ad)
    j0r, fr = jf(gy, yc)
    gxd = gx[idx]
    j0d = j0r[idx]
    fd = fr[idx]
    gud = gu[idx]
    tbin = cbin(ptd, T_PT) * NY + cbin(absyd, T_Y)
    ubin = cbin(lo, U_SOFT) * NH + cbin(hi, U_HARD)
    t = np.ones((NPT, NY))
    U = np.ones((NS, NH))
    changes = []
    for r in range(nround):
        wd = Ad * trow(gxd, j0d, fd, xc, t) * U.ravel()[gud]
        hm = np.bincount(tbin, weights=wd, minlength=NPT * NY).reshape(NPT, NY)
        m = (tT > 50) & (hm > 0)
        t_new = t.copy()
        t_new[m] = t[m] * tT[m] / hm[m]
        wd = Ad * trow(gxd, j0d, fd, xc, t_new) * U.ravel()[gud]
        hu = np.bincount(ubin, weights=wd, minlength=NS * NH).reshape(NS, NH)
        m2 = FREE & (hu > 0)
        U_new = U.copy()
        U_new[m2] = U[m2] * np.maximum(tU[m2], 0) / hu[m2]
        ct = np.max(np.abs(t_new - t) / np.abs(t))
        den = np.where(U != 0, np.abs(U), 1.0)   # a U that is already 0 stays 0 (0/0 counted as no change)
        cu = np.max(np.abs(U_new - U) / den)
        changes.append((ct, cu))
        t, U = t_new, U_new
        if log:
            log("round %d max rel change t %.6g U %.6g" % (r + 1, ct, cu))
    wd = Ad * trow(gxd, j0d, fd, xc, t) * U.ravel()[gud]
    hm = np.bincount(tbin, weights=wd, minlength=NPT * NY).reshape(NPT, NY)
    hu = np.bincount(ubin, weights=wd, minlength=NS * NH).reshape(NS, NH)
    cl, nb = closure(tT, vT, hm, tU, vU, hu)
    return dict(xc=xc, yc=yc, T=t, U=U, closure=cl, nbins=nb, changes=np.array(changes), j0=j0r, f=fr, hm=hm, hu=hu)


def w_rows(A, gx, j0, f, gu, xc, t, U):
    return A * trow(gx, j0, f, xc, t) * U.ravel()[gu]

"""Second implementation of the J/psi model-event weight (task REV21).

Every rule below follows README_FOR_THE_SECOND_IMPLEMENTER.md only.
No other project file was read.
"""
import numpy as np

XL = np.log(22.0 / 30.0)

E_LO = np.array([3.5, 4, 5, 6, 7, 7.5, 8, 8.5, 9, 9.5, 10, 11, 12, 13, 14,
                 16, 18, 20, 25, 30, 40, 1e9])
E_HI = np.array([3.5, 6, 8, 10, 11, 12, 12.5, 13, 13.5, 14, 15, 16, 17, 18,
                 20, 22, 25, 30, 40, 60, 1e9])


def _pt_edges():
    e = [10.0]
    last = 10.0
    while last * 1.10 < 64.0:
        last = last * 1.10
        e.append(last)
    e.append(64.0)
    return np.array(e)


PT = _pt_edges()
PRE = np.exp(np.linspace(np.log(8.99), np.log(150.01), 121))
Y = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4])
YT = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 10.0])
DP = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
               0.50, 0.55, 0.60, 3.2])
EH = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4])

N_Y = 7
N_LO = 21
N_HI = 20
N_PT = 20
N_YT = 9
N_DP = 13
N_EH = 8


def bin_of(v, edges, nclip=None):
    """bin = (number of edges <= value) - 1; optionally clipped to 0..nclip-1."""
    b = np.searchsorted(edges, v, side="right") - 1
    if nclip is not None:
        b = np.clip(b, 0, nclip - 1)
    return b


def curve_L(x, s0, n0, c):
    """Section 5.1.  xm = max(x, XL)."""
    xm = np.maximum(x, XL)
    return (s0 - n0 * xm - 0.5 * c * xm * xm
            - (n0 + c * XL) * np.minimum(x - XL, 0.0))


def curve_drow(xk):
    """Derivative row of section 5.6.3 with respect to (s0, n0, c)."""
    xmk = np.maximum(xk, XL)
    return np.stack([np.ones_like(xk),
                     -xk,
                     -(0.5 * xmk * xmk + XL * np.minimum(xk - XL, 0.0))], axis=1)


def fit_spectrum(B, xg, iy, ilo, ihi, ipt, d_lo, d_hi, d_pt, v_pt,
                 maxiter=3000, tol=1e-6, damping=0.7):
    """Section 5.6.  ipt = -1 means 'no PT bin' (such groups do not enter m_pt)."""
    e1 = np.ones(N_LO)
    e2 = np.ones(N_HI)
    par = np.zeros((N_Y, 3))
    par[:, 1] = 5.0
    par[:, 2] = 1.0
    free1 = (E_LO[1:] <= 14.0) & (d_lo > 0)
    free2 = (E_HI[1:] <= 20.0) & (d_hi > 0)
    haspt = ipt >= 0
    iy_h = iy[haspt]
    ipt_h = ipt[haspt]
    flat = iy_h * N_PT + ipt_h
    valid = d_pt > 300.0
    if not np.any(valid):
        raise RuntimeError("no valid (|y|, pT) bin: d_pt > 300 nowhere")
    vy, vpt = np.nonzero(valid)
    xk = np.log(np.sqrt(PT[vpt] * PT[vpt + 1]) / 30.0)
    arow = curve_drow(xk)
    wbin = d_pt[vy, vpt] ** 2 / v_pt[vy, vpt]
    rtarget = d_pt[vy, vpt]

    passes = 0
    change = np.inf
    u1max = u2max = stepmax = 0.0
    for _ in range(maxiter):
        sg = par[iy]
        W = B * np.exp(curve_L(xg, sg[:, 0], sg[:, 1], sg[:, 2])) \
            * e1[ilo] * e2[ihi]
        s1 = np.bincount(ilo, weights=W, minlength=N_LO)
        u1 = np.ones(N_LO)
        m = free1 & (s1 > 0)
        u1[m] = d_lo[m] / s1[m]
        e1 = e1 * u1

        sg = par[iy]
        W = B * np.exp(curve_L(xg, sg[:, 0], sg[:, 1], sg[:, 2])) \
            * e1[ilo] * e2[ihi]
        s2 = np.bincount(ihi, weights=W, minlength=N_HI)
        u2 = np.ones(N_HI)
        m = free2 & (s2 > 0)
        u2[m] = d_hi[m] / s2[m]
        e2 = e2 * u2

        sg = par[iy]
        W = B * np.exp(curve_L(xg, sg[:, 0], sg[:, 1], sg[:, 2])) \
            * e1[ilo] * e2[ihi]
        mpt = np.bincount(flat, weights=W[haspt],
                          minlength=N_Y * N_PT).reshape(N_Y, N_PT)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.log(rtarget / mpt[vy, vpt])
        good = np.isfinite(r)
        M = np.zeros((3 * N_Y, 3 * N_Y))
        rhs = np.zeros(3 * N_Y)
        for j in range(N_Y):
            sel = good & (vy == j)
            if not np.any(sel):
                continue
            a = arow[sel]
            w = wbin[sel]
            sl = slice(3 * j, 3 * j + 3)
            M[sl, sl] += a.T @ (a * w[:, None])
            rhs[sl] += a.T @ (w * r[sel])
        try:
            step = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(M, rhs, rcond=None)[0]
        par = par + damping * step.reshape(N_Y, 3)

        u1max = float(np.max(np.abs(np.log(u1[free1])))) if np.any(free1) else 0.0
        u2max = float(np.max(np.abs(np.log(u2[free2])))) if np.any(free2) else 0.0
        stepmax = float(np.max(np.abs(step)))
        change = max(u1max, u2max, stepmax)
        passes += 1
        if change < tol:
            break
    return dict(par=par, e1=e1, e2=e2, passes=passes, change=change,
                u1max=u1max, u2max=u2max, stepmax=stepmax)


def rake(w0, t1, t2, g1, g2, maxrounds=200, tol=1e-4):
    """Section 7.  w0 = weight of the fit rows (only fit rows are passed in)."""
    T1 = np.ones(N_LO * N_HI * N_YT)
    T2 = np.ones(N_DP * N_EH)
    g1f = g1.ravel()
    g2f = g2.ravel()
    rounds = 0
    move = np.inf
    for _ in range(maxrounds):
        m1 = np.bincount(t1, weights=w0 * T2[t2], minlength=T1.size)
        n1 = np.where(m1 > 0, g1f / np.where(m1 > 0, m1, 1.0), 0.0)
        m2 = np.bincount(t2, weights=w0 * n1[t1], minlength=T2.size)
        ok = (g2f >= 100.0) & (m2 > 0)
        n2 = np.where(ok, g2f / np.where(ok, m2, 1.0), 1.0)
        denom = np.sum(n2[ok] * g2f[ok])
        n2 = n2 * (np.sum(g2f[ok]) / denom)
        with np.errstate(divide="ignore", invalid="ignore"):
            ln1 = np.abs(np.log(n1 / T1))
            ln2 = np.abs(np.log(n2 / T2))
        sel1 = (n1 > 0) & (T1 > 0)
        a = np.max(ln1[sel1]) if np.any(sel1) else 0.0
        b = np.max(ln2[np.isfinite(ln2)]) if np.any(np.isfinite(ln2)) else 0.0
        move = float(max(a, b))
        T1 = n1
        T2 = n2
        rounds += 1
        if move < tol:
            break
    return dict(T1=T1.reshape(N_LO, N_HI, N_YT), T2=T2.reshape(N_DP, N_EH),
                rounds=rounds, move=move)


def target_masses(sb_mass, ss_mass):
    """Section 2.5 target mass t for sideband pairs given in file order."""
    sb_mass = np.asarray(sb_mass, dtype=np.float64)
    n = sb_mass.size
    if n == 0:
        return np.zeros(0)
    order = np.argsort(sb_mass, kind="stable")
    p = np.sort(np.asarray(ss_mass, dtype=np.float64))
    N = p.size
    if N == 0:
        raise RuntimeError("no same-sign masses for this cell")
    q = (np.arange(n) + 0.5) / n
    qp = (np.arange(N) + 0.5) / N
    t_sorted = np.interp(q, qp, p)
    t = np.empty(n)
    t[order] = t_sorted
    return t


def t1_index(ilo, ihi, iyt):
    return (ilo.astype(np.int64) * N_HI + ihi) * N_YT + iyt


def t2_index(idp, ieh):
    return idp.astype(np.int64) * N_EH + ieh

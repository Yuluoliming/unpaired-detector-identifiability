"""REV19: the two iterations (section 5.6 and section 7), written from the README text."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np

from rev19_common import (XL, E_LO, E_HI, E_PT, NB_LO, NB_HI, NB_PT, NB_Y, curve_q)


def fit_spectrum(B, q1, q2, iy, ilo, ihi, ipt, d_lo, d_hi, d_pt, v_pt,
                 max_passes=3000, tol=1e-6, verbose=False):
    """Section 5.6.  `ipt` = 20 means "no PT bin".  Returns par, e1, e2, passes, last change."""
    e1 = np.ones(NB_LO)
    e2 = np.ones(NB_HI)
    par = np.zeros((NB_Y, 3))
    par[:, 1] = 5.0
    par[:, 2] = 1.0

    free1 = (E_LO[1:] <= 14.0) & (d_lo > 0)
    free2 = (E_HI[1:] <= 20.0) & (d_hi > 0)
    valid = d_pt > 300.0

    xk = np.log(np.sqrt(E_PT[:-1] * E_PT[1:]) / 30.0)
    q1k, q2k = curve_q(xk)
    V = np.stack([np.ones(NB_PT), -q1k, -q2k], axis=1)          # (20, 3), row of 5.6.3
    wbin = np.where(valid, d_pt ** 2 / np.where(v_pt > 0, v_pt, 1.0), 0.0)

    ok_ipt = ipt < NB_PT
    iy_ok = iy[ok_ipt]
    ipt_ok = ipt[ok_ipt]
    flat_ok = iy_ok * NB_PT + ipt_ok
    nflat = NB_Y * NB_PT

    passes = 0
    change = np.inf
    step = np.zeros((NB_Y, 3))
    for p in range(max_passes):
        passes = p + 1
        eL = np.exp(par[iy, 0] - par[iy, 1] * q1 - par[iy, 2] * q2)
        base = B * eL

        # 1. free e1
        s_lo = np.bincount(ilo, weights=base * e2[ihi], minlength=NB_LO)
        u1 = np.ones(NB_LO)
        i1 = np.where(free1 & (s_lo > 0))[0]
        u1[i1] = d_lo[i1] / (e1[i1] * s_lo[i1])
        e1[i1] *= u1[i1]
        # 2. free e2
        s_hi = np.bincount(ihi, weights=base * e1[ilo], minlength=NB_HI)
        u2 = np.ones(NB_HI)
        i2 = np.where(free2 & (s_hi > 0))[0]
        u2[i2] = d_hi[i2] / (e2[i2] * s_hi[i2])
        e2[i2] *= u2[i2]
        # 3. the step of the curves
        wg = base * e1[ilo] * e2[ihi]
        m_pt = np.bincount(flat_ok, weights=wg[ok_ipt], minlength=nflat).reshape(NB_Y, NB_PT)
        step = np.zeros((NB_Y, 3))
        for j in range(NB_Y):
            ok = valid[j] & (m_pt[j] > 0)
            if not ok.any():
                continue
            r = np.log(d_pt[j, ok] / m_pt[j, ok])
            Vj = V[ok]
            Wj = wbin[j, ok]
            A = Vj * Wj[:, None]
            step[j] = np.linalg.solve(A.T @ Vj, A.T @ r)
        par += 0.7 * step

        change = 0.0
        if i1.size:
            change = max(change, float(np.max(np.abs(np.log(u1[i1])))))
        if i2.size:
            change = max(change, float(np.max(np.abs(np.log(u2[i2])))))
        change = max(change, float(np.max(np.abs(step))))
        if verbose and (p < 5 or p % 100 == 0):
            print("  pass %4d change %.3e" % (passes, change))
        if change < tol:
            break

    m_pt = np.bincount(flat_ok, weights=(
        B * np.exp(par[iy, 0] - par[iy, 1] * q1 - par[iy, 2] * q2) * e1[ilo] * e2[ihi])[ok_ipt],
        minlength=nflat).reshape(NB_Y, NB_PT)
    return par, e1, e2, passes, change, m_pt, valid


def rake(w0, i1, i2, fitmask, n_t1, n_t2, g1, g2, max_rounds=200, tol=1e-4, verbose=False):
    """Section 7.  Returns T1, T2, rounds, last move, and the final m1, m2."""
    T1 = np.ones(n_t1)
    T2 = np.ones(n_t2)
    w = w0[fitmask]
    a1 = i1[fitmask]
    a2 = i2[fitmask]

    rounds = 0
    move = np.inf
    for r in range(max_rounds):
        rounds = r + 1
        m1 = np.bincount(a1, weights=w * T2[a2], minlength=n_t1)
        n1 = np.where(m1 > 0, g1 / np.where(m1 > 0, m1, 1.0), 0.0)
        m2 = np.bincount(a2, weights=w * n1[a1], minlength=n_t2)
        ok = (g2 >= 100.0) & (m2 > 0)
        n2 = np.ones(n_t2)
        n2[ok] = g2[ok] / m2[ok]
        den = float(np.sum(n2[ok] * g2[ok]))
        if den > 0:
            n2 *= float(np.sum(g2[ok])) / den
        sel = (n1 > 0) & (T1 > 0)
        d1 = float(np.max(np.abs(np.log(n1[sel] / T1[sel])))) if sel.any() else 0.0
        d2 = float(np.max(np.abs(np.log(n2 / T2))))
        move = max(d1, d2)
        T1 = n1
        T2 = n2
        if verbose and (r < 3 or r % 50 == 0):
            print("  round %4d move %.3e" % (rounds, move))
        if move < tol:
            break
    m1 = np.bincount(a1, weights=w * T2[a2], minlength=n_t1)
    m2 = np.bincount(a2, weights=w * T1[a1], minlength=n_t2)
    return T1, T2, rounds, move, m1, m2

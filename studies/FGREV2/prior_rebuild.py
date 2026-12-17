"""Rebuild P from SPEC section 2.8 (for self-check S5)."""
import numpy as np
import scipy.sparse as sp

NU = 9312
PI = np.pi


def rebuild():
    ell = 0.25
    etac = -2.4 + (np.arange(48) + 0.5) * 0.1
    sE = np.full(48, 2e-3)
    sO = np.where(np.abs(etac) < 1.2, 2e-3, 8e-3)
    I, J, V = [], [], []

    def add_block(idx, val):
        idx = np.asarray(idx)
        I.append(np.repeat(idx, len(idx))); J.append(np.tile(idx, len(idx)))
        V.append(np.full(len(idx) ** 2, val))

    def add_pair(a, b, wgt):
        a = np.asarray(a); b = np.asarray(b); wgt = np.broadcast_to(wgt, a.shape).astype(float)
        I.extend([a, b, a, b]); J.extend([a, b, b, a]); V.extend([wgt, wgt, -wgt, -wgt])

    for off, sc in [(0, sE), (4608, sO)]:
        # bin averages
        for be in range(8):
            for bp in range(12):
                cells = [off + 96 * e + p for e in range(6 * be, 6 * be + 6) for p in range(8 * bp, 8 * bp + 8)]
                add_block(cells, (1 / 48) ** 2 / sc[6 * be] ** 2)
        # smoothness (a) eta differences
        e = np.arange(1, 48)
        wg = 1.0 / (0.5 * (sc[e] + sc[e - 1]) * 0.1 / (0.6 * ell)) ** 2
        p = np.arange(96)
        ee, pp = np.meshgrid(e, p, indexing='ij')
        wgt = np.broadcast_to(wg[:, None], ee.shape)
        add_pair((off + 96 * ee + pp).ravel(), (off + 96 * (ee - 1) + pp).ravel(), wgt.ravel())
        # (b) azimuth differences (periodic)
        ee, pp = np.meshgrid(np.arange(48), np.arange(96), indexing='ij')
        wg = 1.0 / (sc[ee] * (2 * PI / 96) / ((PI / 6) * ell)) ** 2
        add_pair((off + 96 * ee + pp).ravel(), (off + 96 * ee + (pp - 1) % 96).ravel(), wg.ravel())
    # levels and steps for K and L
    for off, sig in [(9216, 0.15), (9264, 3e-3)]:
        for be in range(8):
            add_block([off + e for e in range(6 * be, 6 * be + 6)], (1 / 6) ** 2 / sig ** 2)
        e = np.arange(1, 48)
        wgt = np.full(47, 1.0 / (sig * 0.1 / (0.6 * ell)) ** 2)
        add_pair(off + e, off + e - 1, wgt)
    P = sp.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(NU, NU)).tocsr()
    # wide scale change on E
    s_level = 2e-3
    s_step = 2e-3 * 0.1 / (0.6 * ell)
    l0 = 2e-3 / np.sqrt(12)
    t0 = 2e-3 * 0.1 / (0.6 * ell) / np.sqrt(96)
    Mv = sp.lil_matrix((48, NU))
    for e in range(48):
        Mv[e, 96 * e:96 * e + 96] = 1 / 96
    Mv = Mv.tocsr()
    Mu = sp.lil_matrix((8, 48))
    for b in range(8):
        Mu[b, 6 * b:6 * b + 6] = 1 / 6
    Mu = (Mu.tocsr() @ Mv)
    Dm = Mv[1:] - Mv[:-1]
    W = (1 / s_level ** 2 - 1 / l0 ** 2) * (Mu.T @ Mu) + (1 / s_step ** 2 - 1 / t0 ** 2) * (Dm.T @ Dm)
    return (P + W).tocsr()

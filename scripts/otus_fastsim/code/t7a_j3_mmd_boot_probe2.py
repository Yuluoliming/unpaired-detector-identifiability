# -*- coding: utf-8 -*-
"""Probe 2: bootstrap vs permutation null for the unbiased MMD^2."""
import numpy as np
from scipy.spatial.distance import pdist

SEED = 20261106
SIG = np.array([0.017, 0.004, 0.004])
BLOCK = 256

def kernel_sum(a, b, bw, wa=None, wb=None):
    if wa is None: wa = np.ones(a.shape[0])
    if wb is None: wb = np.ones(b.shape[0])
    total = 0.0
    inv = -0.5 / (bw * bw)
    for i in range(0, a.shape[0], BLOCK):
        xa = a[i:i+BLOCK].astype(np.float32)
        xa2 = np.einsum("ij,ij->i", xa, xa)
        wai = wa[i:i+BLOCK].astype(np.float32)
        for j in range(0, b.shape[0], BLOCK):
            xb = b[j:j+BLOCK].astype(np.float32)
            xb2 = np.einsum("ij,ij->i", xb, xb)
            d2 = xa2[:, None] + xb2[None, :] - 2.0 * (xa @ xb.T)
            np.maximum(d2, 0.0, out=d2)
            d2 *= inv
            np.exp(d2, out=d2)
            d2 *= wai[:, None]
            d2 *= wb[j:j+BLOCK][None, :].astype(np.float32)
            total += float(d2.sum(dtype=np.float64))
    return total

def mmd_w(a, b, bw, wa=None, wb=None):
    ng = a.shape[0]
    if wa is None: wa = np.ones(ng)
    if wb is None: wb = np.ones(b.shape[0])
    sa, sb = float(wa.sum()), float(wb.sum())
    saa, sbb = float((wa*wa).sum()), float((wb*wb).sum())
    haa = (kernel_sum(a, a, bw, wa, wa) - saa) / (sa*sa - saa)
    hbb = (kernel_sum(b, b, bw, wb, wb) - sbb) / (sb*sb - sbb)
    hab = kernel_sum(a, b, bw, wa, wb) / (sa*sb)
    return float(haa + hbb - 2.0*hab)

def run(N, n_boot=60, n_perm=200, n_ref=60):
    rng = np.random.default_rng(SEED + N)
    def draw(n): return rng.standard_normal((n,3)) * SIG
    A, B = draw(N), draw(N)
    bw = float(np.median(pdist(B)))
    Tobs = mmd_w(A, B, bw)
    ref = np.array([mmd_w(draw(N), draw(N), bw) for _ in range(n_ref)])
    boot = []
    for _ in range(n_boot):
        ca = rng.multinomial(N, np.ones(N)/N).astype(float)
        cb = rng.multinomial(N, np.ones(N)/N).astype(float)
        boot.append(mmd_w(A, B, bw, ca, cb))
    boot = np.array(boot)
    pool = np.vstack([A, B])
    perm = []
    for _ in range(n_perm):
        idx = rng.permutation(2*N)
        perm.append(mmd_w(pool[idx[:N]], pool[idx[N:]], bw))
    perm = np.array(perm)
    print("N=%d REF sd %.4e | TOBS %.4e | BOOT(weighted) mean %.4e sd %.4e (mean-Tobs)/sd %.2f sd/ref %.2f | PERM mean %.4e sd %.4e sd/ref %.2f" % (
        N, ref.std(ddof=1), Tobs, boot.mean(), boot.std(ddof=1),
        (boot.mean()-Tobs)/boot.std(ddof=1), boot.std(ddof=1)/ref.std(ddof=1),
        perm.mean(), perm.std(ddof=1), perm.std(ddof=1)/ref.std(ddof=1)))

run(400, n_boot=100, n_perm=400, n_ref=120)
run(2000, n_boot=60, n_perm=200, n_ref=60)

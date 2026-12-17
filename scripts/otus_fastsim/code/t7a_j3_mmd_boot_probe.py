# -*- coding: utf-8 -*-
"""Probe: duplicate-based vs weighted bootstrap of the unbiased MMD^2."""
import numpy as np, json, math
from scipy.spatial.distance import pdist

SEED = 20261106
SIG = np.array([0.017, 0.004, 0.004])
N = 400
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

def mmd_weighted(a, b, bw, wa=None, wb=None):
    if wa is None: wa = np.ones(a.shape[0])
    if wb is None: wb = np.ones(b.shape[0])
    sa = float(wa.sum()); sb = float(wb.sum())
    saa = float((wa*wa).sum()); sbb = float((wb*wb).sum())
    sum_aa = kernel_sum(a, a, bw, wa, wa)
    sum_bb = kernel_sum(b, b, bw, wb, wb)
    sum_ab = kernel_sum(a, b, bw, wa, wb)
    haa = (sum_aa - saa) / (sa*sa - saa)
    hbb = (sum_bb - sbb) / (sb*sb - sbb)
    hab = sum_ab / (sa*sb)
    return float(haa + hbb - 2.0*hab)

def set_bw(b):
    return float(np.median(pdist(b)))

rng = np.random.default_rng(SEED)
def draw(n):
    return rng.standard_normal((n,3)) * SIG

# true sampling distribution of the U-statistic
A0, B0 = draw(N), draw(N)
bw = set_bw(B0)
Tobs = mmd_weighted(A0, B0, bw)
ref = []
for _ in range(120):
    ref.append(mmd_weighted(draw(N), draw(N), bw))
ref = np.asarray(ref)
print("REF mean %.6e sd %.6e" % (ref.mean(), ref.std(ddof=1)))
print("TOBS %.6e" % Tobs)

# one-row-per-event bootstrap
def run(weights_kind):
    vals = []
    for boot in range(200):
        c = rng.multinomial(N, np.ones(N)/N)
        if weights_kind == "dup":
            idx = np.repeat(np.arange(N), c)
            vals.append(mmd_weighted(A0[idx], B0[idx], bw))
        else:
            vals.append(mmd_weighted(A0, B0, bw, c.astype(float), c.astype(float)))
    return np.asarray(vals)

dup = run("dup")
wei = run("weighted")
for name, v in (("DUP", dup), ("WEIGHTED", wei)):
    print("%s mean %.6e sd %.6e  (mean-Tobs)/sd=%.3f  sd/refsd=%.3f" % (
        name, v.mean(), v.std(ddof=1), (v.mean()-Tobs)/v.std(ddof=1), v.std(ddof=1)/ref.std(ddof=1)))

# -*- coding: utf-8 -*-
"""T7a J3 probe: timing of the unbiased 3D MMD^2 estimator at 5000 points.

One-off benchmark, not imported by the evaluation harness.
"""
import time
import numpy as np


def mmd2_unbiased_blocked(a, b, bw, *, block=1024):
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    n = a.shape[0]
    m = b.shape[0]
    inv = np.float32(-1.0 / (2.0 * bw * bw))
    a2 = np.einsum("ij,ij->i", a, a)
    b2 = np.einsum("ij,ij->i", b, b)

    def within(x, x2):
        n_rows = x.shape[0]
        total = np.float32(0.0)
        for start in range(0, n_rows, block):
            xb = x[start:start + block]
            d2 = x2[start:start + block, None] + x2[None, :] - 2.0 * (xb @ x.T)
            np.maximum(d2, 0.0, out=d2)
            np.multiply(d2, inv, out=d2)
            np.exp(d2, out=d2)
            total += d2.sum(dtype=np.float64)
        return (float(total) - n_rows) / (n_rows * (n_rows - 1))

    def cross(x, y, x2, y2):
        total = np.float32(0.0)
        for start in range(0, x.shape[0], block):
            xb = x[start:start + block]
            d2 = x2[start:start + block, None] + y2[None, :] - 2.0 * (xb @ y.T)
            np.maximum(d2, 0.0, out=d2)
            np.multiply(d2, inv, out=d2)
            np.exp(d2, out=d2)
            total += d2.sum(dtype=np.float64)
        return float(total) / (x.shape[0] * y.shape[0])

    return within(a, a2) + within(b, b2) - 2.0 * cross(a, b, a2, b2)


rng = np.random.default_rng(20261106)
n = 5000
a = rng.standard_normal((n, 3)).astype(np.float32)
b = (rng.standard_normal((n, 3)) * np.float32([1.0, 1.0, 1.0])).astype(np.float32)

# bandwidth estimate: median pairwise distance on a 4096 subsample (as v1 does)
from scipy.spatial.distance import pdist
t0 = time.perf_counter()
bw = float(np.median(pdist(a[:4096], metric="euclidean")))
t_bw = time.perf_counter() - t0
print("bandwidth", bw, "est_s", round(t_bw, 3))

t0 = time.perf_counter()
val = mmd2_unbiased_blocked(a, b, bw)
t1 = time.perf_counter() - t0
print("mmd2_unbiased", val, "one_call_s", round(t1, 3))

# null distribution: same distribution, independent samples
vals = []
t0 = time.perf_counter()
for r in range(10):
    aa = rng.standard_normal((n, 3)).astype(np.float32)
    bb = rng.standard_normal((n, 3)).astype(np.float32)
    vals.append(mmd2_unbiased_blocked(aa, bb, bw))
t_all = time.perf_counter() - t0
vals = np.array(vals)
print("null mean", vals.mean(), "se", vals.std(ddof=1) / np.sqrt(vals.size), "per_call_s", round(t_all / 10, 3))
print("projected 2040 calls single core minutes", round(t_all / 10 * 2040 / 60, 1))

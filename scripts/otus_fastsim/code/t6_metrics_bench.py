"""Benchmark MMD timing for H2 planning (temporary)."""

import time

import numpy as np

from otus_fastsim import metrics as M

rng = np.random.default_rng(20261106)
for n in (5000, 20000):
    a = rng.normal(size=(n, 3))
    b = rng.normal(size=(n, 3))
    t0 = time.perf_counter()
    r = M.mmd2(a, b, seed=20261106, max_points=n)
    dt = time.perf_counter() - t0
    print(f"n={n} mmd2={r['mmd2']:.6g} bw={r['bandwidth']:.4g} bw_n={r['bandwidth_n']} time={dt:.2f}s")
    t0 = time.perf_counter()
    r2 = M.mmd2(a, b, seed=20261106, max_points=n)
    print(f"n={n} second={time.perf_counter() - t0:.2f}s")

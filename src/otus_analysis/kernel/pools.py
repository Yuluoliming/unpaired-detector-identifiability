# -*- coding: utf-8 -*-
"""otus_analysis.kernel.pools -- generator-level muon pairs in the layout the kernel takes.

A pool is {"n": n pairs, "q", "pt", "gpt", "eta", "phi"} with 2n entries each: all first muons, then all second
muons (g3fit3_gpu.make_chunk reads muon 1 of pair i at i and muon 2 at n + i).  pt is float32 (the kernel's input),
gpt the same pT in float64 (the divisor of the response), q int8.

read_ztg1r_pool reads the ZTG1-r part files (paths.loc("d_data", "ZTG1-r"), part_*.bin, 22 float32 columns per pair:
pT, eta, phi, charge of muon 1 in columns 3, 4, 5, 6 and of muon 2 in 7, 8, 9, 10) exactly as bg_layer.pools() and
zt_build_ref.build_pool() (scrambled=False) did; the first 24 files are the Z model pool of 2026-11-29 to 2026-12-04
(12,046,333 pairs).
"""
import glob

import numpy as np

from .. import paths

ZTG1R_DIR = ("d_data", "ZTG1-r")
ZTG1R_COLS = 22
ZTG1R_MU = ((3, 7), (4, 8), (5, 9), (6, 10))        # (pT, eta, phi, charge) of muon 1 and muon 2
POOL_KEYS = ("q", "pt", "gpt", "eta", "phi")


def ztg1r_part_files(n=24):
    """The first n ZTG1-r part files in name order."""
    files = sorted(glob.glob(paths.loc(*ZTG1R_DIR, "part_*.bin")))
    if len(files) < n:
        raise FileNotFoundError("{} ZTG1-r part files found, {} needed".format(len(files), n))
    return files[:n]


def read_ztg1r_pool(files):
    """The pool of the given part files, pairs in file order."""
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, ZTG1R_COLS) for p in files])
    (pt1, pt2), (e1, e2), (f1, f2), (q1, q2) = ZTG1R_MU
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])  # noqa: E731
    return {"n": int(a.shape[0]), "q": cat(q1, q2).astype(np.int8), "pt": cat(pt1, pt2).astype(np.float32),
            "gpt": cat(pt1, pt2).astype(np.float64), "eta": cat(e1, e2).astype(np.float32),
            "phi": cat(f1, f2).astype(np.float32)}


def check_pool(pool):
    """Raise if the pool does not have the kernel's layout."""
    n = int(pool["n"])
    for k in POOL_KEYS:
        if k not in pool or np.shape(pool[k]) != (2 * n,):
            raise ValueError("pool[{!r}] must have 2n = {} entries".format(k, 2 * n))
    return n

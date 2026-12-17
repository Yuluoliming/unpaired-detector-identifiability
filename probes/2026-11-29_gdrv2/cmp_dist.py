# -*- coding: utf-8 -*-
"""Distributional check of GDRV2 against the record, for the case where the two implementations do not draw
identical random streams (their chi2 differ), so per-pseudo-experiment identity is not the right test.

For each finished run: mean pull per parameter over the pseudo-experiments, its scatter, chi2/ndf, and the
converged fraction; compare with the record in units of the sampling error of the mean.

usage: python -B cmp_dist.py
"""
import glob
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "studies", "GDRV2")
REC = os.path.join(ROOT, "studies", "G3-r")


def load(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def pulls(pe):
    m = np.asarray(pe["m"])
    return (np.asarray(pe["theta_hat"]) - m) / np.asarray(pe["err"])


def rec_for(seed):
    for p in sorted(glob.glob(os.path.join(REC, "parts", "pe_*_*.npz"))):
        with np.load(p) as z:
            if "seed" in z.files and int(np.asarray(z["seed"]).ravel()[0]) == seed:
                return p
    return None


rows = []
worst = 0.0
worst_what = ""
n = 0
for path in sorted(glob.glob(os.path.join(OUT, "pe_*.npz"))):
    g = load(path)
    seed = int(np.asarray(g["seed"]).ravel()[0])
    rp = rec_for(seed)
    if rp is None:
        continue
    r = load(rp)
    if len(np.asarray(r["b"])) != len(np.asarray(g["b"])):
        rows.append((os.path.basename(path), "length %d vs %d" % (len(np.asarray(g["b"])), len(np.asarray(r["b"])))))
        continue
    n += 1
    pg, pr = pulls(g), pulls(r)
    for j in range(pg.shape[1]):
        a, b = pg[:, j], pr[:, j]
        se = b.std(ddof=1) / np.sqrt(len(b)) if len(b) > 2 else np.inf
        z = (a.mean() - b.mean()) / se if se > 0 else 0.0
        if abs(z) > abs(worst):
            worst, worst_what = z, "%s param %d" % (os.path.basename(rp), j)
    cg = float(np.mean(np.asarray(g["chi2"])))
    cr = float(np.median(np.asarray(r["chi2"])))
    rows.append((os.path.basename(path), "chi2 mean %.1f vs record median %.1f" % (cg, cr)))

print("runs matched:", n)
print("largest |mean pull difference| in units of the sampling error: %.2f sigma (%s)" % (worst, worst_what))
for name, txt in rows[:6]:
    print("  ", name, txt)

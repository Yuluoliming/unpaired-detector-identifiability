# -*- coding: utf-8 -*-
"""Reference arrays that the existing files do not hold (kit of DSREV1; CPU; reads existing code and data, writes new files only).

1. Z_same_entryfold.npz : the "no requirement" variant of the Z rows with folds = entry mod 10 (the existing nd_data_Z.npz
   uses another fold rule, so only its fold sums are comparable).  Same loop as probes/2026-12-09_global_track_rule/gt_data_z.py,
   variant "_same" only, using that file's own helper functions (nd_data.fill, nd_data.row_of).
2. derived_counts.json : the number of event indices that occur in two consecutive parts of the simulated muon dataset.
Output: D:/otus_program_data/dsrev1_ref/
"""
import glob, json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ROOT = "C:/Users/AhrixMarin/Desktop/otus_program"
NDIR = ROOT + "/probes/2026-12-03_network_step2_data"
sys.path.insert(0, NDIR); sys.path.insert(0, ROOT + "/probes/2026-12-09_global_track_rule")
import nd_data as D   # noqa
OUT = "D:/otus_program_data/dsrev1_ref"
os.makedirs(OUT, exist_ok=True)
NF, NBIN = D.NF, D.NBIN
cfg = D.RES["Z"]
hw = np.load(NDIR + "/nd_windows.npz")["hw_Z"]
os_, ss_ = np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 4, 8))
for p in sorted(glob.glob("D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm?.npz")):
    with np.load(p) as d:
        g = lambda k: np.asarray(d[k]).astype(np.float64)
        m, e1, e2, f1, f2, q1 = g("m"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
        opp = np.asarray(d["os"]).astype(bool); fold = np.asarray(d["entry"]).astype(np.int64) % NF
    base = (m >= cfg["read"][0]) & (m < cfg["read"][1])
    pos1 = q1 > 0
    k = base & opp
    ep, en = np.where(pos1, e1, e2)[k], np.where(pos1, e2, e1)[k]
    fp, fn = np.where(pos1, f1, f2)[k], np.where(pos1, f2, f1)[k]
    D.fill(os_, cfg, hw, D.row_of(ep, fp, en, fn), fold[k], m[k], 1.0)
    k = base & ~opp
    D.fill(ss_, cfg, hw, D.row_of(e1[k], f1[k], e2[k], f2[k]), fold[k], m[k], 0.5)
    D.fill(ss_, cfg, hw, D.row_of(e2[k], f2[k], e1[k], f1[k]), fold[k], m[k], 0.5)
np.savez_compressed(OUT + "/Z_same_entryfold.npz", os=os_, ss=ss_, band=np.zeros((NF, NBIN, 2)))
shared = 0; prev = None
for p in sorted(glob.glob("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/part-*.npz")):
    with np.load(p) as z:
        e = z["event_index"]; f, l = int(e[0]), int(e[-1])
    if prev is not None and f == prev:
        shared += 1
    prev = l
json.dump({"event_indices_present_in_two_consecutive_parts": shared}, open(OUT + "/derived_counts.json", "w"), indent=1)
print("done", shared)

# -*- coding: utf-8 -*-
"""Smoke test: S0 identity and permutation invariance on a small jpsi world."""
import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT, "repo", "src"))
from otus_fastsim.closure.keyed_rng import event_key
from otus_fastsim.closure.keyedchain import (run_chain, sample_entries_keyed,
                                             four_array, four_dict)
from otus_fastsim.closure.pseudo import load_b0
from otus_fastsim.truth.fsr_kernel import FsrKernel
from otus_fastsim.truth.rebuild import kin_from_muons, muons_from_kinematics
from otus_fastsim.anchors import cells as cellgrid

P = PROJECT
d = os.path.join(P, "work", "truth", "embed_v1", "jpsi")
z = np.load(os.path.join(d, "e0_p1__nominal.npz"))
w = z["weight"]
keep = w > 0
print("peak pairs", int(keep.sum()), "of", w.size)
idx = np.flatnonzero(keep)[:5000]
pt1, eta1, phi1 = z["pt1"][idx].astype(np.float64), z["eta1"][idx].astype(np.float64), z["phi1"][idx].astype(np.float64)
pt2, eta2, phi2 = z["pt2"][idx].astype(np.float64), z["eta2"][idx].astype(np.float64), z["phi2"][idx].astype(np.float64)
q1, q2 = z["q1"][idx].astype(np.float64), z["q2"][idx].astype(np.float64)
wid = w[idx].astype(np.float64)
ids = (z["shard"][idx].astype(np.int64) * 10**12 + z["row"][idx].astype(np.int64) * 10**6 + z["event_id"][idx].astype(np.int64))
keys = event_key(ids)

kern = FsrKernel.load(os.path.join(P, "work", "priors", "fsr_v2", "fsr_kernel_v1.npz"), state="jpsi", variant="nominal")
fb = FsrKernel.load(os.path.join(P, "work", "priors", "fsr_v2", "fsr_kernel_v1.npz"), state="jpsi", variant="single")
print("kernel bins", [b["weight"].size for b in kern.bins], "single", fb.bins[0]["weight"].size)

onis = np.hypot(pt1*np.cos(phi1)+pt2*np.cos(phi2), pt1*np.sin(phi1)+pt2*np.sin(phi2))
ent, nfb = sample_entries_keyed(kern, onis, keys, 0, purpose="world_kernel", fallback=fb)
print("world entries fallback", nfb, "onia_pt max", onis.max())
m0 = 3.0969
mu1, mu2 = None, None
from otus_fastsim.truth.rebuild import rebuild_at_mass_4vec
mu1, mu2 = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0)
t1, t2 = four_array(mu1), four_array(mu2)
k1 = kin_from_muons(four_dict(t1)); k2 = kin_from_muons(four_dict(t2))

def apply(ent):
    return kern.apply_entries(t1, t2, ent)

tt1, tt2 = apply(ent)
kt1 = kin_from_muons(four_dict(tt1)); kt2 = kin_from_muons(four_dict(tt2))

model = load_b0()

t0 = time.time()
acc_o, diag_o = run_chain(kt1["pt"], kt1["eta"], kt1["phi"], q1,
                          kt2["pt"], kt2["eta"], kt2["phi"], q2, wid, keys,
                          region="jpsi", n_os=3, model=model)
print("O wall", round(time.time()-t0,2), diag_o)

t0 = time.time()
acc_s0, diag_s0 = run_chain(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, wid, keys,
                            region="jpsi", n_os=3, model=model,
                            kernel={"mode": "world", "entries": ent,
                                    "apply": lambda a, b, e: kern.apply_entries(a, b, e)})
print("S0 wall", round(time.time()-t0,2), diag_s0)

h_o = acc_o.histogram(); h_s0 = acc_s0.histogram()
print("S0 == O histogram:", np.array_equal(h_o, h_s0), "maxdiff", float(np.abs(h_o-h_s0).max()))

perm = np.random.default_rng(7).permutation(pt1.size)
acc_p, _ = run_chain(kt1["pt"][perm], kt1["eta"][perm], kt1["phi"][perm], q1[perm],
                     kt2["pt"][perm], kt2["eta"][perm], kt2["phi"][perm], q2[perm],
                     wid[perm], keys[perm], region="jpsi", n_os=3, model=model)
print("permutation invariant:", np.array_equal(acc_p.histogram(), h_o),
      "maxdiff", float(np.abs(acc_p.histogram()-h_o).max()))
print("total entries", int(h_o.sum()))
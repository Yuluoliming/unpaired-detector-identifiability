# -*- coding: utf-8 -*-
"""Smoke 2: build_world + pseudo_copy + S0 identity on a small real V6 world."""
import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
P = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(P, "repo", "src"))
from otus_fastsim.closure.keyed_rng import event_key
from otus_fastsim.closure.keyedchain import run_chain, four_dict
from otus_fastsim.closure.ladder import build_world, pseudo_copy
from otus_fastsim.closure.pseudo import load_b0
from otus_fastsim.closure.chains import window_edges
from otus_fastsim.truth.fsr_kernel import FsrKernel

d = np.load(os.path.join(P, "work", "truth", "embed_v1", "jpsi", "e0_p1__nominal.npz"))
w = d["weight"]
idx = np.flatnonzero(w > 0)[:3000]
pt1 = d["pt1"][idx].astype(np.float64); eta1 = d["eta1"][idx].astype(np.float64); phi1 = d["phi1"][idx].astype(np.float64)
pt2 = d["pt2"][idx].astype(np.float64); eta2 = d["eta2"][idx].astype(np.float64); phi2 = d["phi2"][idx].astype(np.float64)
q1 = d["q1"][idx].astype(np.float64); q2 = d["q2"][idx].astype(np.float64)
wgt = w[idx].astype(np.float64)
ids = (d["shard"][idx].astype(np.int64) * 10**15 + d["row"][idx].astype(np.int64) * 10**6 + d["event_id"][idx].astype(np.int64))
keys = event_key(ids)
kpath = os.path.join(P, "work", "priors", "fsr_v2", "fsr_kernel_v2.npz")
kern = FsrKernel.load(kpath, state="jpsi", variant="nominal")
fb = FsrKernel.load(kpath, state="jpsi", variant="single")
t0 = time.time()
world = build_world(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, wgt, keys, "jpsi", kern, fb)
print("world built", round(time.time()-t0, 2), "s, fallback", world["n_fallback"], "mass median", np.median(world["mass"]))
model = load_b0()
t0 = time.time()
pseudo = pseudo_copy(world["mu1"], world["mu2"], q1, q2, keys, model)
print("pseudo", round(time.time()-t0, 2), "s accepted", int(pseudo["accepted"].sum()), "/", keys.size)

acc_o, diag_o = run_chain(mu1=world["mu1"], mu2=world["mu2"], q1=q1, q2=q2,
                          weight=wgt, keys=keys, region="jpsi", n_os=50, model=model)
acc_s0, diag_s0 = run_chain(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, wgt, keys,
                            region="jpsi", n_os=50, model=model,
                            kernel={"mode": "world", "entries": world["entries"],
                                    "apply": lambda a, b, e: kern.apply_entries(a, b, e)})
print("O entries", diag_o["n_entries"], "S0 entries", diag_s0["n_entries"])
print("S0 == O:", np.array_equal(acc_o.histogram(), acc_s0.histogram()),
      "maxdiff", float(np.abs(acc_o.histogram()-acc_s0.histogram()).max()))
print("hist sum O", float(acc_o.histogram().sum()))
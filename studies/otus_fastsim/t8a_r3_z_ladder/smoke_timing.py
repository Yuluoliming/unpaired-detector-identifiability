
# -*- coding: utf-8 -*-
import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
P = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(P, "repo", "src"))
from otus_fastsim.closure.pseudo import load_b0
from otus_fastsim.closure.keyedchain import run_chain, four_array
from otus_fastsim.closure.keyed_rng import event_key
from otus_fastsim.truth.rebuild import muons_from_kinematics
from otus_fastsim.closure.chains import ChainAccumulator
from otus_fastsim.anchors import fit as af

print("numpy", np.__version__, "torch", torch.__version__, "threads", torch.get_num_threads())
t0=time.time(); model = load_b0(); print("load_b0 %.2fs" % (time.time()-t0))
d = np.load(os.path.join(P, "work", "closure", "cz_pseudo_val.npz"))
n = 20000
idx = np.arange(n)
g = {k: d["gen_"+k][idx] for k in ("pt1","eta1","phi1","pt2","eta2","phi2","q1","q2")}
keys = event_key(d["event_id"][idx])
m1 = muons_from_kinematics(g["pt1"], g["eta1"], g["phi1"]); m2 = muons_from_kinematics(g["pt2"], g["eta2"], g["phi2"])
mu1 = {k: m1[k] for k in ("px","py","pz","e")}; mu2 = {k: m2[k] for k in ("px","py","pz","e")}
t0=time.time()
acc, diag = run_chain(mu1=mu1, mu2=mu2, q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model)
dt = time.time()-t0
print("four-vector chain 20k x50: %.2fs -> %.1f s per 488k" % (dt, dt*488819/n), "entries", diag["n_entries"])
t0=time.time()
mass = np.zeros(n)  # placeholder
from otus_fastsim.closure.chains import mass_from_kin
mg = mass_from_kin(g["pt1"],g["eta1"],g["phi1"],g["pt2"],g["eta2"],g["phi2"])
acc2, diag2 = run_chain(pt1=g["pt1"], eta1=g["eta1"], phi1=g["phi1"], pt2=g["pt2"], eta2=g["eta2"], phi2=g["phi2"], q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model, mass=mg)
print("kinematics chain 20k x50: %.2fs entries %d" % (time.time()-t0, diag2["n_entries"]))
h = acc.histogram(); s = acc.sumw2_histogram()
print("hist shape", h.shape, "sum", h.sum(), "sumw2", s.sum())
t0=time.time(); res = af.multi_start(af.fit_weighted_sim, h.reshape(-1), s.reshape(-1), "z", background="exponential", sigma0s=(0.5,1,1.5,2,3)); print("fit 0.02 x5 starts: %.2fs" % (time.time()-t0), "mu %.4f sigma %.4f chi2/ndf %.3f conv %s" % (res.params[1], res.params[2], res.chi2_ndf, res.converged))
# 0.1 GeV fit via temporary WINDOWS change
edges = np.arange(70.0, 110.0+1e-9, 0.1)
h01 = np.zeros(edges.size-1); s01 = np.zeros(edges.size-1)
hg = h.reshape(20, 2000); sg = s.reshape(20, 2000)
for c in (4,8,9,13,14,19):
    h01 += hg[c].reshape(400,5).sum(1); s01 += sg[c].reshape(400,5).sum(1)
old = af.WINDOWS["z"]
af.WINDOWS["z"] = (70.0, 110.0, 0.1)
try:
    t0=time.time(); res01 = af.multi_start(af.fit_weighted_sim, h01, s01, "z", background="exponential", sigma0s=(0.5,1,1.5,2,3)); print("fit 0.1 x5 starts: %.2fs" % (time.time()-t0), "mu %.4f sigma %.4f chi2/ndf %.3f" % (res01.params[1], res01.params[2], res01.chi2_ndf))
finally:
    af.WINDOWS["z"] = old
print("mem GB:", np.round(np.array([1]),0))

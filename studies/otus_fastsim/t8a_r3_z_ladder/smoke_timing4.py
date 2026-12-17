
# -*- coding: utf-8 -*-
import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import torch
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception as e:
    print("interop:", e)
P = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(P, "repo", "src"))
from otus_fastsim.closure.pseudo import load_b0
from otus_fastsim.closure.keyedchain import run_chain
from otus_fastsim.closure.keyed_rng import event_key
from otus_fastsim.truth.rebuild import muons_from_kinematics
from otus_fastsim.closure.chains import mass_from_kin
from otus_fastsim.anchors import fit as af
model = load_b0()
d = np.load(os.path.join(P, "work", "closure", "cz_pseudo_val.npz"))
n = 20000
idx = np.arange(n)
g = {k: d["gen_"+k][idx] for k in ("pt1","eta1","phi1","pt2","eta2","phi2","q1","q2")}
keys = event_key(d["event_id"][idx])
mg = mass_from_kin(g["pt1"],g["eta1"],g["phi1"],g["pt2"],g["eta2"],g["phi2"])
m1 = muons_from_kinematics(g["pt1"], g["eta1"], g["phi1"]); m2 = muons_from_kinematics(g["pt2"], g["eta2"], g["phi2"])
mu1 = {k: m1[k] for k in ("px","py","pz","e")}; mu2 = {k: m2[k] for k in ("px","py","pz","e")}
t0=time.time()
acc, diag = run_chain(pt1=g["pt1"][:500], eta1=g["eta1"][:500], phi1=g["phi1"][:500], pt2=g["pt2"][:500], eta2=g["eta2"][:500], phi2=g["phi2"][:500], q1=g["q1"][:500], q2=g["q2"][:500], weight=np.ones(500), keys=keys[:500], region="z", n_os=5, model=model, mass=mg[:500])
print("warmup %.2fs" % (time.time()-t0), flush=True)
for label, kw in (("kin", dict(pt1=g["pt1"], eta1=g["eta1"], phi1=g["phi1"], pt2=g["pt2"], eta2=g["eta2"], phi2=g["phi2"], mass=mg)),
                  ("4vec", dict(mu1=mu1, mu2=mu2))):
    t0=time.time()
    acc, diag = run_chain(q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model, **kw)
    dt = time.time()-t0
    print(label, "20k x50 %.2fs -> 488k %.0fs entries %d" % (dt, dt*488819.0/n, diag["n_entries"]), flush=True)
h = acc.histogram(); s = acc.sumw2_histogram()
h6 = h[[4,8,9,13,14,19]].sum(0); s6 = s[[4,8,9,13,14,19]].sum(0)
t0=time.time(); res = af.multi_start(af.fit_weighted_sim, h6, s6, "z", background="exponential", sigma0s=(0.5,1,1.5,2,3)); print("fit 2000 bins x5: %.2fs mu %.3f sigma %.3f chi2/ndf %.2f" % (time.time()-t0, res.params[1], res.params[2], res.chi2_ndf), flush=True)
edges = np.arange(70.0, 110.0+1e-9, 0.1)
h01 = np.zeros(400); s01 = np.zeros(400)
for c in (4,8,9,13,14,19):
    h01 += h[c].reshape(400,5).sum(1); s01 += s[c].reshape(400,5).sum(1)
old = af.WINDOWS["z"]; af.WINDOWS["z"] = (70.0,110.0,0.1)
try:
    t0=time.time(); res01 = af.multi_start(af.fit_weighted_sim, h01, s01, "z", background="exponential", sigma0s=(0.5,1,1.5,2,3)); print("fit 400 bins x5: %.2fs mu %.3f sigma %.3f chi2/ndf %.2f" % (time.time()-t0, res01.params[1], res01.params[2], res01.chi2_ndf), flush=True)
finally:
    af.WINDOWS["z"] = old

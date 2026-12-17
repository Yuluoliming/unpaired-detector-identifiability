
# -*- coding: utf-8 -*-
import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
P = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(P, "repo", "src"))
from otus_fastsim.closure.pseudo import load_b0
from otus_fastsim.closure.keyedchain import run_chain
from otus_fastsim.closure.keyed_rng import event_key
from otus_fastsim.truth.rebuild import muons_from_kinematics
from otus_fastsim.closure.chains import mass_from_kin
model = load_b0()
d = np.load(os.path.join(P, "work", "closure", "cz_pseudo_val.npz"))
n = 20000
idx = np.arange(n)
g = {k: d["gen_"+k][idx] for k in ("pt1","eta1","phi1","pt2","eta2","phi2","q1","q2")}
keys = event_key(d["event_id"][idx])
mg = mass_from_kin(g["pt1"],g["eta1"],g["phi1"],g["pt2"],g["eta2"],g["phi2"])
m1 = muons_from_kinematics(g["pt1"], g["eta1"], g["phi1"]); m2 = muons_from_kinematics(g["pt2"], g["eta2"], g["phi2"])
mu1 = {k: m1[k] for k in ("px","py","pz","e")}; mu2 = {k: m2[k] for k in ("px","py","pz","e")}
acc, diag = run_chain(pt1=g["pt1"][:500], eta1=g["eta1"][:500], phi1=g["phi1"][:500], pt2=g["pt2"][:500], eta2=g["eta2"][:500], phi2=g["phi2"][:500], q1=g["q1"][:500], q2=g["q2"][:500], weight=np.ones(500), keys=keys[:500], region="z", n_os=5, model=model, mass=mg[:500])
print("warmup done")
for label, kw in (("kin", dict(pt1=g["pt1"], eta1=g["eta1"], phi1=g["phi1"], pt2=g["pt2"], eta2=g["eta2"], phi2=g["phi2"], mass=mg)),
                  ("4vec", dict(mu1=mu1, mu2=mu2))):
    t0=time.time()
    acc, diag = run_chain(q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model, **kw)
    dt=time.time()-t0
    print(label, "20k x50: %.2fs entries %d -> full-sample %.0fs" % (dt, diag["n_entries"], dt*488819/n))
t0=time.time(); acc4, d4 = run_chain(q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model, mu1=mu1, mu2=mu2)
print("4vec repeat: %.2fs" % (time.time()-t0))
t0=time.time(); acck, dk = run_chain(q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model, pt1=g["pt1"], eta1=g["eta1"], phi1=g["phi1"], pt2=g["pt2"], eta2=g["eta2"], phi2=g["phi2"], mass=mg)
print("kin repeat: %.2fs" % (time.time()-t0))
h4 = acc4.histogram(); hk = acck.histogram()
print("hist equal:", np.array_equal(h4, hk), "max abs diff", np.abs(h4-hk).max(), "n entries", d4["n_entries"], dk["n_entries"])

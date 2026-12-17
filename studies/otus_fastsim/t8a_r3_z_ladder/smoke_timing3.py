
# -*- coding: utf-8 -*-
import sys, os, time, cProfile, pstats, io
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
n = 4000
idx = np.arange(n)
g = {k: d["gen_"+k][idx] for k in ("pt1","eta1","phi1","pt2","eta2","phi2","q1","q2")}
keys = event_key(d["event_id"][idx])
mg = mass_from_kin(g["pt1"],g["eta1"],g["phi1"],g["pt2"],g["eta2"],g["phi2"])
m1 = muons_from_kinematics(g["pt1"], g["eta1"], g["phi1"]); m2 = muons_from_kinematics(g["pt2"], g["eta2"], g["phi2"])
mu1 = {k: m1[k] for k in ("px","py","pz","e")}; mu2 = {k: m2[k] for k in ("px","py","pz","e")}
run_chain(pt1=g["pt1"][:200], eta1=g["eta1"][:200], phi1=g["phi1"][:200], pt2=g["pt2"][:200], eta2=g["eta2"][:200], phi2=g["phi2"][:200], q1=g["q1"][:200], q2=g["q2"][:200], weight=np.ones(200), keys=keys[:200], region="z", n_os=2, model=model, mass=mg[:200])
print("warmup done", flush=True)
def bench(label, fn, reps=2):
    ts=[]
    for _ in range(reps):
        t0=time.time(); acc, diag = fn(); ts.append(time.time()-t0)
    print(label, "n=%d n_os=50 times %s entries %d" % (n, np.round(ts,2), diag["n_entries"]), flush=True)
    return acc
acc4 = bench("4vec", lambda: run_chain(q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model, mu1=mu1, mu2=mu2))
acck = bench("kin", lambda: run_chain(q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model, pt1=g["pt1"], eta1=g["eta1"], phi1=g["phi1"], pt2=g["pt2"], eta2=g["eta2"], phi2=g["phi2"], mass=mg))
h4, hk = acc4.histogram(), acck.histogram()
print("hist equal:", np.array_equal(h4, hk), "max abs diff", float(np.abs(h4-hk).max()), flush=True)
pr = cProfile.Profile(); pr.enable()
run_chain(q1=g["q1"], q2=g["q2"], weight=np.ones(n), keys=keys, region="z", n_os=50, model=model, mu1=mu1, mu2=mu2)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(18)
print(s.getvalue(), flush=True)

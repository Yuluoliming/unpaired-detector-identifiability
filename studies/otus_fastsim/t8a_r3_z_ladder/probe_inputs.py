
# -*- coding: utf-8 -*-
import sys, os, time, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
P = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(P, "repo", "src"))
from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.truth.rebuild import mass_of, muons_from_kinematics
from otus_fastsim.closure.keyed_rng import event_key

d = np.load(os.path.join(P, "work", "closure", "cz_pseudo_val.npz"))
print("keys:", d.files)
for k in d.files:
    a = d[k]
    print(" ", k, a.dtype, a.shape, "min", float(np.min(a)) if a.size else None, "max", float(np.max(a)) if a.size else None)
eid = d["event_id"]
print("event_id unique:", np.unique(eid).size, "sorted:", bool(np.all(np.diff(eid) > 0)), "first", eid[:5], "last", eid[-3:])
g_pt1, g_eta1, g_phi1 = d["gen_pt1"].astype(float), d["gen_eta1"].astype(float), d["gen_phi1"].astype(float)
g_pt2, g_eta2, g_phi2 = d["gen_pt2"].astype(float), d["gen_eta2"].astype(float), d["gen_phi2"].astype(float)
m1 = muons_from_kinematics(g_pt1, g_eta1, g_phi1); m2 = muons_from_kinematics(g_pt2, g_eta2, g_phi2)
mgen = mass_of({k: m1[k] + m2[k] for k in ("px","py","pz","e")})
print("gen mass: mean %.5f median %.5f std %.4f min %.4f max %.4f" % (mgen.mean(), np.median(mgen), mgen.std(), mgen.min(), mgen.max()))
print("gen mass quantiles", np.round(np.quantile(mgen, [0.001,0.01,0.05,0.5,0.95,0.99,0.999]),3))
print("gen mass within [81,101]:", int(np.count_nonzero((mgen>=81)&(mgen<101))), "of", mgen.size)
# gen cells
g = cellgrid.assign(g_pt1, g_eta1, g_pt2, g_eta2)
cell = np.where(g["valid"], g["cell"], -1)
zcells = [cellgrid.cell_index(i,j) for i in range(4) for j in (3,4)]
usable = [c for c in zcells if c not in (3,18)]
print("z cells:", zcells, "usable:", usable, [cellgrid.cell_label(*cellgrid.cell_from_index(c)) for c in usable])
for c in zcells:
    print("  cell", c, cellgrid.cell_label(*cellgrid.cell_from_index(c)), "n_gen", int(np.count_nonzero(cell==c)))
print("n in usable gen cells:", int(np.count_nonzero(np.isin(cell, usable))))
print("n valid:", int(g["valid"].sum()), "n total:", eid.size)
# reco side
rpt1, reta1 = d["reco_pt1"].astype(float), d["reco_eta1"].astype(float)
rpt2, reta2 = d["reco_pt2"].astype(float), d["reco_eta2"].astype(float)
rmass = mass_of({k: muons_from_kinematics(rpt1, reta1, d["reco_phi1"])[k] + muons_from_kinematics(rpt2, reta2, d["reco_phi2"])[k] for k in ("px","py","pz","e")})
print("reco mass mean %.4f std %.4f" % (rmass.mean(), rmass.std()), "in [81,101):", int(np.count_nonzero((rmass>=81)&(rmass<101))))
rg = cellgrid.assign(rpt1, reta1, rpt2, reta2)
rcell = np.where(rg["valid"], rg["cell"], -1)
print("reco accepted:", int((np.abs(reta1)<2.4).sum()), "reco cells usable:", int(np.count_nonzero(np.isin(rcell, usable))))
mt = np.load(os.path.join(P, "work", "priors", "fsr_v2", "z_mass_table_v2.npz"))
print("mass table keys:", mt.files)
for k in mt.files:
    a = mt[k]; print(" ", k, a.dtype, a.shape)
    if a.ndim==1 and a.size>10:
        print("   sorted:", bool(np.all(np.diff(a)>=0)), "min %.4f max %.4f median %.4f" % (a.min(), a.max(), np.median(a)))
k2 = np.load(os.path.join(P, "work", "priors", "fsr_v2", "fsr_kernel_v2.npz"))
print("kernel v2 n keys:", len(k2.files), "Z bin0 x1 size", k2["23__onia_bin0_x1"].shape, "weight sum", float(k2["23__onia_bin0_weight"].sum()))
print("has 23__onia_bin1_x1?", "23__onia_bin1_x1" in k2)
k1 = np.load(os.path.join(P, "work", "priors", "fsr_v2", "fsr_kernel_v1.npz"))
print("kernel v1 Z bin0 n", k1["23__onia_bin0_x1"].shape, "sum w", float(k1["23__onia_bin0_weight"].sum()))

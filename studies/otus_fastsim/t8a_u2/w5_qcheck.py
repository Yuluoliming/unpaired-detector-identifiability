# -*- coding: utf-8 -*-
import os, sys, json
import numpy as np
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]
from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.closure.chains import mass_from_kin
p = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz")
pt1, eta1, phi1, q1 = (p["reco_pt1"], p["reco_eta1"], p["reco_phi1"], p["reco_q1"])
pt2, eta2, phi2, q2 = (p["reco_pt2"], p["reco_eta2"], p["reco_phi2"], p["reco_q2"])
m = mass_from_kin(pt1, eta1, phi1, pt2, eta2, phi2)
g = cellgrid.assign(pt1, eta1, pt2, eta2)
allowed = np.asarray([cellgrid.cell_index(i, j) for i, j in cellgrid.cells_for("z")], dtype=np.int64)
inreg = np.isin(np.where(g["valid"], g["cell"], -1).astype(np.int64), allowed)
cells = np.where(g["valid"] & inreg, g["cell"], -1).astype(np.int64)
in_peak = (m >= 81.0) & (m < 101.0)
keep = np.zeros(m.size, dtype=bool)
for cell in range(cellgrid.N_CELLS):
    cm = cells == cell
    if not np.any(cm): continue
    pk = np.flatnonzero(cm & in_peak)
    keep[pk[:1000000]] = True
idx = np.flatnonzero(keep)
print("n", m.size, "n_sel", idx.size, "first idx", idx[:5], "last", idx[-3:])
print("q1[idx] vs q1[:n_sel] equal frac", float(np.mean(q1[idx] == q1[:idx.size])))
print("q2[idx] vs q2[:n_sel] equal frac", float(np.mean(q2[idx] == q2[:idx.size])))
# implied l1 label for selected pairs
q1s, q2s = q1[idx], q2[idx]
print("selected charge pairs: ++ %.4f +- %.4f -+ %.4f -- %.4f" % (
  np.mean((q1s>0)&(q2s>0)), np.mean((q1s>0)&(q2s<0)), np.mean((q1s<0)&(q2s>0)), np.mean((q1s<0)&(q2s<0))))
print("slice q1[:n] composition: ++ %.4f +- %.4f -+ %.4f -- %.4f" % (
  np.mean((q1[:idx.size]>0)&(q2[:idx.size]>0)), np.mean((q1[:idx.size]>0)&(q2[:idx.size]<0)),
  np.mean((q1[:idx.size]<0)&(q2[:idx.size]>0)), np.mean((q1[:idx.size]<0)&(q2[:idx.size]<0))))

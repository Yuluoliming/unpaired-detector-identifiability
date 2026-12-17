import os
import numpy as np
p = os.path.join("work", "closure", "cz_pseudo_val.npz")
z = np.load(p)
from otus_fastsim.truth.rebuild import muons_from_kinematics, sum_four, mass_of
m1 = muons_from_kinematics(z["reco_pt1"].astype(float), z["reco_eta1"].astype(float), z["reco_phi1"].astype(float))
m2 = muons_from_kinematics(z["reco_pt2"].astype(float), z["reco_eta2"].astype(float), z["reco_phi2"].astype(float))
m = mass_of(sum_four(m1, m2))
np.savez("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/smoke_mass_table.npz", onia_m=m, note=np.array("SMOKE ONLY: pseudo-data reco masses, not the U3 Z lineshape"))
print(float(m.min()), float(np.median(m)), float(m.max()), m.size)

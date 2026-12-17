# -*- coding: utf-8 -*-
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
from otus_fastsim.anchors import fit as af

for state, region in (("jpsi","jpsi"), ("psi2s","psi2s")):
    z = np.load(str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r_v2")/("v2_shape_%s.npz" % state)))
    c, v = z["counts"], z["sumw2"]
    for tag, kw in (("default", {}), ("tight", dict(sigma_bounds=(0.001,0.2)))):
        r = af.fit_free_crystal_ball(c, region, sumw2=v, **kw) if tag=="default" else af.multi_start(af.fit_free_crystal_ball, c, region, sumw2=v, **kw)
        p = dict(zip(r.names, r.params)); e = dict(zip(r.names, r.errors))
        print(state, tag, "conv", r.converged, "chi2/ndf %.2f" % r.chi2_ndf,
              "mu %.5f+-%.5f sigma %.5f+-%.5f alpha %.4f+-%.4f n %.3f+-%.3f" % (p["mu"], e["mu"], p["sigma"], e["sigma"], p["alpha"], e["alpha"], p["n"], e["n"]),
              "at_bound", [k for k,vv in r.at_bound.items() if vv], "obj", r.objective)

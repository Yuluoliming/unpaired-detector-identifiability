# -*- coding: utf-8 -*-
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
from otus_fastsim.anchors import fit as af

N_FIX = 29.853843142828072
SB = (0.001, 0.2)

def fit_cb_fixed_n(counts, sumw2, region, n_fix=N_FIX, sigma_bounds=SB):
    lo, hi, width = af.WINDOWS[region]
    x = af.bin_centers(lo, hi, width)
    xs, ys = x, np.asarray(counts, float)
    vs = np.asarray(sumw2, float)
    x0 = float(np.mean(xs)); bkg = af.QuadraticBackground(x0)
    def shape(xx, mu, sigma, alpha):
        return af.CrystalBall(alpha, n_fix, af.MASSES[region])(xx, mu, sigma)
    def model(p):
        return p[0]*shape(xs, p[1], p[2], p[3]) + bkg(xs, p[4], p[5], p[6])
    A0, mu0, base = af._initial_peak(xs, ys)
    p0 = [A0, mu0, 0.03, 1.5, base, 0.0, 0.0]
    lo_b = [0.0, lo, sigma_bounds[0], 0.3, 0.0, -np.inf, -np.inf]
    hi_b = [np.inf, hi, sigma_bounds[1], 5.0, np.inf, np.inf, np.inf]
    bounds = list(zip(lo_b, hi_b)); names = ["A","mu","sigma","alpha","b0","b1","b2"]
    objective, ws, okind = af._weighted_objective(ys, vs, model, "pearson")
    res = af._minimise(objective, p0, bounds, 40000)
    p = np.asarray(res.x, float)
    ndf = int(np.count_nonzero(vs > 0) - p.size)
    return dict(params=dict(zip(names, p.tolist())),
                errors=dict(zip(names, af._hessian_errors(objective, p).tolist())),
                chi2=float(objective(p)), ndf=ndf, chi2_ndf=float(objective(p))/max(ndf,1),
                converged=bool(res.success), at_bound=[k for k,v in af._bound_flags(p,bounds).items() if v],
                weight_scale=float(ws), objective_kind=okind)

for state in ("jpsi","psi2s"):
    z = np.load(str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r_v2")/("v2_shape_%s.npz" % state)))
    out = fit_cb_fixed_n(z["counts"], z["sumw2"], state)
    print(state, "FIXED n=29.8538:", out)

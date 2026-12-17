# -*- coding: utf-8 -*-
import sys, time, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import rev14 as R
D = r"D:\otus_program_data\g3r_review_kit\inputs"
run, folder = sys.argv[1], sys.argv[2]     # K_a_g0_1  pe_K_a_g0_1_3
t0 = time.time()
T = np.load(os.path.join(D, folder, "task.npz"), allow_pickle=True)
thstar = T["theta_star"]; Jm = T["J"]; C = T["C"]; psig = T["prior_sigma"]; sv = T["sqrt_diag_V_tot"]
uZ = T["used_Z"]; uJ = T["used_J"]
rZ = R.load_sample(os.path.join(D, "ref2_Z.npz")); rJ = R.load_sample(os.path.join(D, "ref2_J.npz"))
print("ref2 n =", rZ["n"], rJ["n"], "sum weights J", rJ["weight"].sum(), flush=True)
M = R.Model(rZ, rJ, uZ, uJ)
Sobs = M.S(thstar)
print("S2(theta*) non-finite:", int((~np.isfinite(Sobs)).sum()), flush=True)
S0 = M.S(np.zeros(12)); cache = {"z": S0}
def Sfun(th):
    if not np.any(th): return cache["z"]
    return M.S(th)
tol = sv * 1e-3
th, nf, chi2, conv, th1, _, steps = R.fit(Sobs, Sfun, Jm, C, psig, tol, 15, finite_mask=np.isfinite(Sobs))
print("m =", th); print("theta* =", thstar)
print("n_fits", nf, "converged", conv)
print("last step / tol per fit:", [round(float(np.max(np.abs(s) / tol)), 4) for s in steps])
print("theta1 within 2 prior widths:", bool(np.all(np.abs(th1) <= 2 * psig)), "max |theta1|/psig = %.4f" % np.max(np.abs(th1) / psig))
np.savez("m_%s.npz" % run, m=th, m_n_fits=np.int64(nf), converged=np.bool_(conv))
print("total %.1f s" % (time.time() - t0))

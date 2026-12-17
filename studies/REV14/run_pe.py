# -*- coding: utf-8 -*-
import sys, time, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import rev14 as R
D = r"D:\otus_program_data\g3r_review_kit\inputs"
folder = sys.argv[1]               # e.g. pe_K_a_g0_1_3
tag = folder[3:]
t0 = time.time()
T = np.load(os.path.join(D, folder, "task.npz"), allow_pickle=True)
thstar = T["theta_star"]; m = T["m"]; Jm = T["J"]; C = T["C"]; psig = T["prior_sigma"]; sv = T["sqrt_diag_V_tot"]
uZ = T["used_Z"]; uJ = T["used_J"]
print(tag, "config", T["configuration"], "n_d_Z", T["n_d_Z"], "n_d_J", T["n_d_J"], "used bins", uZ.sum(), uJ.sum(), flush=True)
# C block-diagonal 3x3 per bin, bin-major ordering check
nb = uZ.sum() + uJ.sum()
off = C.copy()
for b in range(nb):
    off[3 * b:3 * b + 3, 3 * b:3 * b + 3] = 0
print("C max off-block |entry| =", np.abs(off).max(), " block (0) diag:", np.diag(C)[:3], flush=True)
# pseudo-data
dZ = R.load_sample(os.path.join(D, folder, "data_Z.npz")); dJ = R.load_sample(os.path.join(D, folder, "data_J.npz"))
assert dZ["n"] == T["n_d_Z"] and dJ["n"] == T["n_d_J"]
stZ = R.bin_stats(dZ, thstar, "Z"); stJ = R.bin_stats(dJ, thstar, "J")
Sobs = R.stat_vector(stZ, stJ, uZ, uJ)
print("same-charge pairs seen: Z", stZ["same_charge"], "J", stJ["same_charge"])
print("pairs binned in used+unused bins: Z", stZ["n"].sum(), "J", stJ["n"].sum(), "| entries in used bins: Z", stZ["n"][uZ].sum(), "J", stJ["n"][uJ].sum())
print("min entries in a used bin: Z", stZ["n"][uZ].min(), "J", stJ["n"][uJ].min())
nonfin = ~np.isfinite(Sobs)
print("non-finite pseudo-data statistics:", int(nonfin.sum()), flush=True)
del dZ, dJ
# model
t1 = time.time()
mZ = R.load_sample(os.path.join(D, folder, "model_Z.npz")); mJ = R.load_sample(os.path.join(D, folder, "model_J.npz"))
print("loaded model in %.1f s; n = %d, %d" % (time.time() - t1, mZ["n"], mJ["n"]), flush=True)
M = R.Model(mZ, mJ, uZ, uJ)
t2 = time.time()
S0 = M.S(np.zeros(12))
print("S(0) in %.1f s; non-finite model statistics: %d" % (time.time() - t2, int((~np.isfinite(S0)).sum())), flush=True)
cache = {"z": S0}
def Sfun(th):
    if not np.any(th):
        return cache["z"]
    t = time.time(); s = M.S(th); print("  S(theta) in %.1f s" % (time.time() - t), flush=True); return s
tol = sv / 10.0
fin = np.isfinite(Sobs)
th, nf, chi2, conv, th1, S0f, steps = R.fit(Sobs, Sfun, Jm, C, psig, tol, 5, finite_mask=fin)
pull = (th - m) / sv
print("n_fits", nf, "converged", conv, "chi2 %.4f" % chi2, "n statistics used", int(fin.sum()), "nu", int(fin.sum()) - 12)
print("first step within 2 prior widths for all 12:", bool(np.all(np.abs(th1) <= 2 * psig)), " max |theta1|/psig = %.4f" % np.max(np.abs(th1) / psig))
print("theta_hat", th); print("m         ", m); print("pull      ", pull)
print("last steps / tol:", [float(np.max(np.abs(s) / tol)) for s in steps])
# diagnostic only: J theta* vs S_obs - S(0)
d = (Sobs - S0)[fin]; lin = (Jm @ thstar)[fin]
Ci = np.linalg.inv(C[np.ix_(fin, fin)])
r = d - lin
print("diagnostic (internal): chi2 of (Sobs-S0 - J theta*) = %.2f for %d statistics" % (r @ Ci @ r, int(fin.sum())))
np.savez("part_%s.npz" % tag, S_obs=Sobs, S_model_at_zero=S0, theta_hat=th, n_fits=np.int64(nf), chi2=np.float64(chi2),
         pull=pull, theta1=th1, converged=np.bool_(conv), n_nonfinite=np.int64(nonfin.sum()))
print("total %.1f s" % (time.time() - t0))

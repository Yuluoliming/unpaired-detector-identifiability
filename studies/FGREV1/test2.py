import os, sys, time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgrev1_core as C
import fgrev1_eval as E

ROOT = r"D:\otus_program_data\fgrev1_kit\smoke\inputs"
cfg = C.load_config(ROOT)
x1 = np.load(os.path.join(ROOT, "x_pass1.npy"))
xs = np.load(os.path.join(ROOT, "x_stored.npy"))
P, parts = C.load_priors(ROOT)
A = np.load(os.path.join(ROOT, "functionals_A.npy"))
fd = np.load(os.path.join(ROOT, "fd_directions.npy"))
scale = np.load(os.path.join(ROOT, "scale.npy"))

blocks = []
for blk in ["Z", "J"]:
    d = C.load_block(ROOT, blk)
    su = E.build_setup(d, C.load_data(ROOT, blk), cfg, blk, x1)
    blocks.append((d, su))
rbg = {su["block"]: E.rows_by_group(su) for d, su in blocks}

t0 = time.time()
H, g, F, chi = E.build_Hg(xs, blocks, P, rbg)
print("build H,g", round(time.time() - t0, 2), "s  F", F, "parts", chi)
print("H sym max", float(np.max(np.abs(H - H.T))))

fac = cho_factor(H, lower=True, overwrite_a=False)
xstep = cho_solve(fac, g)
print("newton step max/scale", float(np.max(np.abs(xstep) / scale)))
sd = E.sd48(fac, A)
est = A @ xs
print("est48", est[:5], "sd48", sd[:5])


def F_of(x):
    tot = E.prior_quadratic(P, x)
    for d, su in blocks:
        ev = E.block_eval(x, d, su)
        cp, cm, cv, _, _ = E.chi2_parts(ev, su)
        tot += cp + cm + cv
    return tot


h = 1e-5
print("direction  -2 u.g   fd        rel")
for k in range(5):
    u = fd[k]
    fp = F_of(xs + h * u)
    fm = F_of(xs - h * u)
    dfd = (fp - fm) / (2 * h)
    gn = -2.0 * float(u @ g)
    print(k, gn, dfd, abs(gn - dfd) / max(abs(dfd), 1e-300))

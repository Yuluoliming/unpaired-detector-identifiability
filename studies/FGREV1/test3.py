import os, sys, time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgrev1_core as C
import fgrev1_eval as E

ROOT = r"D:\otus_program_data\fgrev1_kit\smoke\inputs"
cfg = C.load_config(ROOT)
xs = np.load(os.path.join(ROOT, "x_stored.npy"))
x1 = np.load(os.path.join(ROOT, "x_pass1.npy"))
P, parts = C.load_priors(ROOT)
scale = np.load(os.path.join(ROOT, "scale.npy"))

qs = float(xs @ (P @ xs))
qr = C.prior_quadratic_rebuilt(xs, cfg)
print("prior sparse", qs, "rebuilt", qr, "reldiff", abs(qs - qr) / max(abs(qs), 1e-300))
ps = sum(parts.values())
d = (ps - P)
print("parts diff nnz", d.nnz, "max", abs(d).max() if d.nnz else 0.0)
facP = cho_factor(P.toarray(), lower=True)
print("P cholesky ok")

blocks = []
for blk in ["Z", "J"]:
    d_ = C.load_block(ROOT, blk)
    su = E.build_setup(d_, C.load_data(ROOT, blk), cfg, blk, x1)
    blocks.append((d_, su))
rbg = {su["block"]: E.rows_by_group(su) for d_, su in blocks}

x = np.zeros(9312)
for it in range(12):
    t0 = time.time()
    H, g, F, chi = E.build_Hg(x, blocks, P, rbg)
    fac = cho_factor(H, lower=True, overwrite_a=True)
    dx = cho_solve(fac, g)
    lam = 1.0
    for _ in range(5):
        xnew = x + lam * dx
        Fn = E.prior_quadratic(P, xnew)
        for d_, su in blocks:
            ev = E.block_eval(xnew, d_, su)
            cp, cm, cv, _, _ = E.chi2_parts(ev, su)
            Fn += cp + cm + cv
        if Fn <= F:
            break
        lam /= 2.0
    step = float(np.max(np.abs(lam * dx) / scale))
    x = xnew
    print(it, "F", round(F, 4), "Fn", round(Fn, 4), "lam", lam, "step/scale", step,
          "time", round(time.time() - t0, 1))
    if step < 1e-3:
        print("converged")
        break
print("x diff stored max", float(np.max(np.abs(x - xs))))
print("x diff pass1 max", float(np.max(np.abs(x - x1))))


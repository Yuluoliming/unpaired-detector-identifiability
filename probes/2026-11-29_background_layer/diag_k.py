# -*- coding: utf-8 -*-
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_layer as B

z = np.load(B.CACHE)
rng = np.random.default_rng(7)


def diag(res, cell, T=3000):
    i = B.SETUP[res]["cells"].index(cell)
    os_h, ss_h, f = z["os_" + res][i], z["ss_" + res][i], z["f_" + res][i]
    c, win, lo, hi, x = B.masks(res)
    ctrl, iw, xw = (lo | hi), np.flatnonzero(win), x[win]
    s = ss_h[0]; d = os_h[0]
    A = np.stack([f, s, x * s], axis=-1)[ctrl]
    u, cov, chi2, ndf = B.solve_k(x, d, s, f, ctrl)
    kt = np.array([B.K_TRUE[0], B.K_TRUE[1]])
    mu = A @ np.array([max(u[0], 0.0), kt[0], kt[1]])
    y = rng.poisson(np.clip(mu, 0, None), size=(T, mu.size)).astype(float)
    S = rng.poisson(np.broadcast_to(s, (T, s.size))).astype(float)
    sc = s[ctrl]
    w = 1.0 / np.clip(y, 1.0, None)
    for _ in range(5):
        M = np.einsum("tc,ci,cj->tij", w, A, A)
        uu = np.linalg.solve(M, np.einsum("tc,tc,ci->ti", w, y, A)[..., None])[..., 0]
        b = np.einsum("ci,ti->tc", A[:, 1:], uu[:, 1:])
        w = 1.0 / (np.clip(y, 1.0, None) + b * b / sc)
    Cov = np.linalg.inv(M)
    emp = np.cov(uu[:, 1:].T)
    # the ideal covariance: the generating variance of y
    var = mu + (mu - A[:, 0] * max(u[0], 0.0)) ** 2 / sc
    Cid = np.linalg.inv((A * (1.0 / var)[:, None]).T @ A)
    print(res, cell, "nctrl", int(ctrl.sum()), "ss min/med/max", int(s[iw].min()), float(np.median(s[iw])), int(s[iw].max()))
    print("  k0,k1 nominal %.3f %.3f   Cov %.4f %.4f %.4f" % (u[1], u[2], cov[1, 1], cov[1, 2], cov[2, 2]))
    print("  empirical  %.4f %.4f %.4f" % (emp[0, 0], emp[0, 1], emp[1, 1]))
    print("  ideal      %.4f %.4f %.4f" % (Cid[1, 1], Cid[1, 2], Cid[2, 2]))
    print("  emp/Cov diag %.3f %.3f   emp/ideal diag %.3f %.3f" % (
        emp[0, 0] / cov[1, 1], emp[1, 1] / cov[2, 2], emp[0, 0] / Cid[1, 1], emp[1, 1] / Cid[2, 2]))
    print("  nominal ns %.3e  ctrl data total %.3e  A cols norms %.3e %.3e" % (u[0], d[ctrl].sum(), *( np.linalg.norm(A[:, j]) for j in range(3))))


for res, cell in (("Z", 4), ("Z", 19), ("J", 13), ("J", 17)):
    diag(res, cell)

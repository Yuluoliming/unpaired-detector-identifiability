# -*- coding: utf-8 -*-
"""A literal implementation of task_book/FITREV1_payload/SPEC.md, reading only the kit.

This is the sandbox run of the payload (CLAUDE.md: the payload is run before it is sent). It imports nothing
from the fit library, so agreement with reference.npz (which was produced by calling kfit/kbase) says the
text of the specification describes what the code does. It is NOT an independent second implementation: it
was written by the session that read the code.

usage: python -B literal.py <payload dir> <out dir>
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")


class Kit:
    def __init__(self, d):
        self.a = np.load(os.path.join(d, "fit_inputs.npz"))
        self.s = json.load(open(os.path.join(d, "start.json"), encoding="utf-8"))
        self.prior = self.a["prior"]
        self.res = self.s["resonances"]
        self.cells = {r: self.s["cells"][r] for r in self.res}
        self.off = {}
        o = 12
        for r in self.res:
            self.off[r] = o
            o += 4 * len(self.cells[r])
        self.npar = o

    def g(self, r, c, name):
        return self.a["%s_%d_%s" % (r, c, name)]


def block(x, K, r, sd=None, with_prior=True):
    theta = x[:12]
    cells = K.cells[r]
    m_res = K.s["m_res"][r]
    S = np.array([float(K.g(r, c, "S")) for c in cells])
    M = S / S.sum()
    per = [x[K.off[r] + 4 * i:K.off[r] + 4 * i + 4] for i in range(len(cells))]
    Ltot = sum(float(p[0]) for p in per)
    out = []
    for i, c in enumerate(cells):
        N_m, N_c, k0, k1 = per[i]
        fw, m_m, v_m, q_m = K.g(r, c, "base4") + K.g(r, c, "der").T @ theta
        xc, dc, fc, sc = (K.g(r, c, n) for n in ("xc", "dc", "fc", "sc"))
        kv = k0 + k1 * xc
        pred = fc * N_c + kv * sc
        if sd is None:
            den = np.sqrt(np.maximum(dc, 1.0) + np.maximum(kv, 0.0) ** 2 * sc)
        else:
            den = sd[r][i]
        out.append((dc - pred) / den)
        xw, sw, mu_b, v_b, q_b = (K.g(r, c, n) for n in ("xw", "sw", "mu_b", "v_b", "q_b"))
        N_w = fw * N_m
        ws = (k0 + k1 * xw) * sw
        mb = mu_b + m_res
        B, M1, M2, Q = ws.sum(), ws @ mb, ws @ (v_b + mb * mb), ws @ q_b
        n = N_w + B
        bm = M1 / B
        vsum = M2 - M1 * M1 / B
        mean = (N_w * m_m + M1) / n
        var = (N_w * (v_m + (m_m - mean) ** 2) + vsum + B * (bm - mean) ** 2) / (n - 1.0)
        chg = (N_w * q_m + Q) / n
        d4 = K.g(r, c, "data4") - np.array([n, mean, var, chg])
        out.append(np.linalg.solve(K.g(r, c, "Lh"), d4))
        out.append(np.array([(N_c - N_m) / max(K.s["tail_sigma"] * float(K.g(r, c, "N_m0")), 1.0)]))
    if with_prior:
        out.append(theta / K.prior)
    out.append(np.array([(float(per[i][0]) / (Ltot * M[i]) - 1.0) / K.s["sig_delta"][r]
                         for i in range(len(cells))]))
    return np.concatenate(out)


def resid(x, K, cfg, sd=None):
    return np.concatenate([block(x, K, r, sd, with_prior=(cfg == "P2" or r == K.res[0])) for r in K.res])


def sd_at(x, K):
    out = {}
    for r in K.res:
        lst = []
        for i, c in enumerate(K.cells[r]):
            N_m, N_c, k0, k1 = x[K.off[r] + 4 * i:K.off[r] + 4 * i + 4]
            kv = k0 + k1 * K.g(r, c, "xc")
            mu = np.maximum(K.g(r, c, "fc") * N_c + kv * K.g(r, c, "sc"), 0.0)
            lst.append(np.sqrt(np.maximum(mu, 1.0) + np.maximum(kv, 0.0) ** 2 * K.g(r, c, "sc")))
        out[r] = lst
    return out


def steps(x, K):
    h = np.zeros(x.size)
    h[:12] = 1e-3 * K.prior
    for j in range(12, x.size):
        kind = (j - 12) % 4
        h[j] = 1e-4 * max(abs(x[j]), (1.0, 1.0, 1e-3, 1e-4)[kind])
    return h


def jac(x, K, cfg, sd=None):
    h = steps(x, K)
    cols = []
    for j in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[j] += h[j]
        xm[j] -= h[j]
        cols.append((resid(xp, K, cfg, sd) - resid(xm, K, cfg, sd)) / (2 * h[j]))
    return np.stack(cols, axis=1)


def scaled_inverse(A):
    s = np.sqrt(np.diag(A))
    return np.linalg.pinv(A / np.outer(s, s), rcond=1e-12) / np.outer(s, s)


def gn(x, K, cfg, tol, sd=None):
    x = x.copy()
    moves = []
    for _ in range(40):
        r0 = resid(x, K, cfg, sd)
        J = jac(x, K, cfg, sd)
        d = np.linalg.lstsq(J, -r0, rcond=None)[0]
        cov = scaled_inverse(J.T @ J)
        x = x + d
        moves.append(float(np.max(np.abs(d) / np.sqrt(np.diag(cov)))))
        if moves[-1] < tol:
            break
    return x, moves


def main():
    payload, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=False)
    t0 = time.time()
    K = Kit(payload)
    x0, xt = K.a["x0"], K.a["x_test"]
    ans = {"r_x0": resid(x0, K, "P2"), "r_xt": resid(xt, K, "P2"), "J_x0": jac(x0, K, "P2")}
    for cfg in ("P2", "P1"):
        for tag, tol in (("adopted", 1e-2), ("tight", 1e-4)):
            x1, mv1 = gn(x0, K, cfg, tol)
            r1 = resid(x1, K, cfg)
            sd = sd_at(x1, K)
            x2, mv2 = gn(x1, K, cfg, tol, sd)
            r2 = resid(x2, K, cfg, sd)
            J2 = jac(x2, K, cfg, sd)
            cov = scaled_inverse(J2.T @ J2)
            p = "%s_%s_" % (cfg, tag)
            ans.update({p + "x1": x1, p + "x2": x2, p + "chi2": np.array([r1 @ r1, r2 @ r2]),
                        p + "iters": np.array([len(mv1), len(mv2)], float),
                        p + "sd": np.concatenate([np.concatenate(sd[r]) for r in K.res]),
                        p + "r2": r2, p + "sigma": np.sqrt(np.diag(cov)), p + "cov_theta": cov[:12, :12]})
            print("%s chi2 %.6f %.6f iters %d %d" % (p, r1 @ r1, r2 @ r2, len(mv1), len(mv2)), flush=True)
    np.savez(os.path.join(out, "answers.npz"), **ans)
    print("arrays %d  %.1f s" % (len(ans), time.time() - t0))


if __name__ == "__main__":
    main()

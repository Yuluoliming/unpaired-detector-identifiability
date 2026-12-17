# -*- coding: utf-8 -*-
"""Fit the data under the adopted Neyman control-bin denominator and under the frozen-denominator metric.

The closure (kjoint_toy.py, KJT_FIXEDVAR and KJT_TWOPASS) says the observed count in its own denominator biases
c_g0 by +0.44 sigma and kappa_g1 by -0.49 sigma relative to a frozen denominator, and widens their median-based
pull widths from 1.00/1.02 to 1.38/1.31; the two-pass version (denominators frozen at the pass-one solution)
reproduces the truth-frozen metric to 0.012 sigma.  This script asks what that does to the twelve numbers quoted
on data.

Predictions, written before the run:
  M1: with the frozen denominator the data values move as c_g0 down by 0.30 to 0.60 sigma, kappa_g0 up by 0.10 to
      0.25, kappa_g1 up by 0.35 to 0.65, every other direction by less than 0.15.
  M2: chi2_sol of the frozen-denominator metric stays within 10 units of the adopted one in both resonances.
  M3: the quoted sigma of c_g0 and kappa_g1 change by less than 5 per cent.

The first version of this script walked away from the stored solutions (J/psi chi2 440.2 -> 449.3 already under
the adopted metric) because a plain Gauss-Newton step in these nearly flat directions is not a descent step; the
damped step with a halving line search leaves the stored solutions in place (max step 0.002 sigma) and is what
this version uses.

Output: kmetric.json.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE,
          os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
          os.path.join(ROOT, "task_book", "G3_payload"),
          os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("KF_J_MODEL", "ktheta_v5_J_jpg2full_full.json")
import kfit as KF
import kjoint_toy as T

T.KF = KF
KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]

BASE = {"Z": "data_fit_floor_Z.json", "J": "data_fit_floor_J_jpg2full.json"}


class Metric:
    def __init__(self, res, b, sd=None):
        self.res, self.b, self.sd = res, b, sd

    def r(self, par):
        return KF.residuals(par, self.res, self.b["recs"], self.b["data"], self.b["base"],
                            self.b["der"], self.b["S"], self.b["N_m0"], self.C4, None, self.sd)

    def jac(self, par):
        p0 = np.array(par, float)
        st = KF.steps_of(p0, self.res)
        J = np.zeros((self.r(p0).size, p0.size))
        for j in range(p0.size):
            pp, pm = p0.copy(), p0.copy()
            pp[j] += st[j]
            pm[j] -= st[j]
            J[:, j] = (self.r(pp) - self.r(pm)) / (2 * st[j])
        return J

    def freeze(self, par):
        self.C4 = KF.whiteners(par, self.res, self.b["recs"], self.b["data"], self.b["base"],
                               self.b["der"], self.b["S"])
        return self


def sd_of(par, res, b):
    out = []
    theta, Lr, per = KF.unpack(par, res)
    for k, c in enumerate(KF.CELLS[res]):
        rec = b["recs"][k]
        N_m, N_c, k0, k1 = per[c]
        kv = k0 + k1 * rec["xc"]
        mu = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
        out.append(np.sqrt(np.maximum(mu, 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"]))
    return out


def gn(m, par0, iters=40, tol=1e-3):
    par = np.array(par0, float)
    chi2 = float((m.r(par) ** 2).sum())
    sig, it = None, 0
    for it in range(1, iters + 1):
            r0 = m.r(par)
            J = m.jac(par)
            d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
            cov = KF.scaled_cov(J.T @ J)
            sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
            lam, ok, pn, cn = 1.0, False, par, chi2
            while lam > 1e-6:
                pn = par + lam * d
                cn = float((m.r(pn) ** 2).sum())
                if cn <= chi2 + 1e-9:
                    ok = True
                    break
                lam *= 0.5
            if not ok:
                done = True
                break
            step = float(np.max(np.abs(lam * d) / sig))
            par, chi2 = pn, cn
            if step < tol:
                break
    chi2 = float((m.r(par) ** 2).sum())
    return par, chi2, it, sig


def run(res):
    b = T.setup(res)
    par0 = np.array(json.load(open(os.path.join(HERE, BASE[res]), encoding="utf-8"))["par"], float)
    mN = Metric(res, b).freeze(par0)
    p1, c1, it1, s1 = gn(mN, par0)
    mF = Metric(res, b, sd_of(p1, res, b)).freeze(p1)
    p2, c2, it2, s2 = gn(mF, p1)
    return {"nrow": int(mN.r(p2).size), "ndf": int(mN.r(p2).size - p2.size),
            "chi2_adopted": c1, "chi2_fixed": c2,
            "theta_adopted": p1[:12].tolist(), "theta_fixed": p2[:12].tolist(),
            "sigma_adopted": s1[:12].tolist(), "sigma_fixed": s2[:12].tolist(),
            "shift_over_sigma": ((p2 - p1) / s2)[:12].tolist(),
            "sigma_ratio": (s2 / s1)[:12].tolist(), "iters": [int(it1), int(it2)],
            "par_fixed": p2.tolist()}


def main():
    t0 = time.time()
    out = {"names": list(KF.NAMES), "res": {}}
    for res in ("Z", "J"):
        out["res"][res] = run(res)
        r = out["res"][res]
        print("%s: chi2 %.3f -> %.3f (ndf %d)  %.1f s" % (res, r["chi2_adopted"], r["chi2_fixed"],
                                                     r["ndf"], time.time() - t0), flush=True)
        for k, n in enumerate(KF.NAMES):
            print("  %-8s %+.6e -> %+.6e  (%+.2f sigma, sigma ratio %.3f)"
                  % (n, r["theta_adopted"][k], r["theta_fixed"][k], r["shift_over_sigma"][k],
                     r["sigma_ratio"][k]), flush=True)
    json.dump(out, open(os.path.join(HERE, "kmetric.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kmetric.json  %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
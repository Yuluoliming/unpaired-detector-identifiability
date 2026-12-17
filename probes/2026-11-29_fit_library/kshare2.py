# -*- coding: utf-8 -*-
"""The injection list recomputed on the two-pass baseline (Ziqing, 2026-11-29 order: denominators and the tail
first, the baseline rebuilt once, then the injection test).

The rule is the frozen 6.7 one in its two-resonance form: share_J = 1 - sigma_joint^2 / sigma_Zonly^2, where
sigma_joint comes from kbase.json (the pass-two joint solution, whiteners refrozen there, as kjoint's rule says)
and sigma_Zonly from the same two-pass pipeline with every J/psi row dropped -- yields included, not just the theta
columns (the first implementation of this dropped only the columns and every share came out negative).

Predictions, written before the run:
  Q1  at least eight of the ten parameters of the draft's preview stay in the list (0.7);
  Q2  the two that stay out are s_g0 and d_g1 again (0.6);
  Q3  every share moves by less than 0.03 (0.6).

usage: python -B kshare2.py   (writes kshare2.json)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

os.environ.setdefault("KF_J_MODEL", "ktheta_v5_J_jpg2full_full.json")
import kfit as KF
import kbase as KB

KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]

PREVIEW_IN = ["a_g0", "kappa_g0", "c_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "eps_g1"]
PREVIEW_OUT = ["s_g0", "d_g1"]


def sd_z(x, ctx):
    b = ctx["Z"]
    theta, Lr, per = KF.unpack(np.asarray(x, float), "Z")
    lst = []
    for k, c in enumerate(KF.CELLS["Z"]):
        rec = b["recs"][k]
        N_m, N_c, k0, k1 = per[c]
        kv = k0 + k1 * rec["xc"]
        mu = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
        lst.append(np.sqrt(np.maximum(mu, 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"]))
    return lst


def refreeze_z(x, ctx):
    b = ctx["Z"]
    b["C4"] = KF.whiteners(np.asarray(x, float), "Z", b["recs"], b["data"], b["base"], b["der"], b["S"])


def r_z(x, ctx):
    b = ctx["Z"]
    return KF.residuals(x, "Z", b["recs"], b["data"], b["base"], b["der"], b["S"], b["N_m0"],
                        b["C4"], None, ctx["sd"])


def jac_z(x, ctx):
    st = np.zeros(32)
    st[:12] = 1e-3 * np.array(KF.PRIOR, float)
    st[12:] = KF.steps_of(x, "Z")[12:]
    J = np.zeros((r_z(x, ctx).size, 32))
    for j in range(32):
        pp, pm = x.copy(), x.copy()
        pp[j] += st[j]
        pm[j] -= st[j]
        J[:, j] = (r_z(pp, ctx) - r_z(pm, ctx)) / (2 * st[j])
    return J


def gn_z(x0, ctx, iters=40, tol=1e-2):
    x = np.array(x0, float)
    it = 0
    for it in range(iters):
        r0 = r_z(x, ctx)
        J = jac_z(x, ctx)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        x = x + d
        mv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
        if mv < tol:
            break
    return x, it + 1, mv


def main():
    t0 = time.time()
    b = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    xj = np.array(b["par"], float)
    sig_joint = np.array(b["sigma"], float)[:12]
    xp1 = np.array(b["par_pass1"], float)

    ctx = {"Z": KB.setup("Z")}
    refreeze_z(xj[:32], ctx)
    sd = sd_z(xp1[:32], ctx)
    ctx["sd"] = sd
    x1, it1, mv1 = gn_z(xj[:32], ctx)
    ctx["sd"] = sd_z(x1, ctx)
    x2, it2, mv2 = gn_z(x1, ctx)
    r2 = r_z(x2, ctx)
    J2 = jac_z(x2, ctx)
    cov2 = KF.scaled_cov(J2.T @ J2)
    sig_z = np.sqrt(np.maximum(np.diag(cov2), 1e-300))[:12]
    st = {"chi2": float(r2 @ r2)}

    share = 1.0 - (sig_joint / sig_z) ** 2
    lst = []
    for k, nm in enumerate(KF.NAMES):
        lst.append({"name": nm, "sigma_joint": float(sig_joint[k]), "sigma_zonly": float(sig_z[k]),
                    "share_J": float(share[k]), "in": bool(share[k] >= 0.5)})
    inside = [d["name"] for d in lst if d["in"]]
    outside = [d["name"] for d in lst if not d["in"]]
    prev = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    old_share = {}
    if "share_J" in prev:
        for nm, v in zip(KF.NAMES, prev["share_J"]):
            old_share[nm] = float(v)
    overlap = len(set(inside) & set(PREVIEW_IN))
    print("Z-only chi2 %.3f iters %d/%d  sigma first %.4e" % (st["chi2"], it1, it2, sig_z[0]), flush=True)
    for d in lst:
        print("  %-9s joint %.4e  Zonly %.4e  share %.3f  %s"
              % (d["name"], d["sigma_joint"], d["sigma_zonly"], d["share_J"], "IN" if d["in"] else "out"), flush=True)
    print("in: %s" % ", ".join(inside), flush=True)
    print("out: %s" % ", ".join(outside), flush=True)
    print("Q1 overlap with the draft's ten: %d/10" % overlap, flush=True)
    print("Q2 the two left out are s_g0 and d_g1: %s" % (set(outside) == set(PREVIEW_OUT)), flush=True)
    if old_share:
        dm = max(abs(d["share_J"] - old_share.get(d["name"], np.nan)) for d in lst)
        print("Q3 max |share - kjoint share| %.4f" % dm, flush=True)
    out = {"in": inside, "out": outside, "rows": lst, "chi2_zonly": st["chi2"],
           "overlap_with_preview": int(overlap), "names": list(KF.NAMES),
           "note": "share_J on the kbase two-pass baseline: sigma_joint from kbase.json, sigma_Zonly from the same "
                   "two-pass pipeline with every J/psi row and yield parameter dropped"}
    json.dump(out, open(os.path.join(HERE, "kshare2.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kshare2.json  %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

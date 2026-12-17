# -*- coding: utf-8 -*-
"""The weighted Z table joined to the rebuilt fit.

Z table: probes/2026-12-03_z_table_weighted (a Sonnet subagent's compile): the adopted ZTG1-r pool with the weight
A x T x U on generator-level quantities, which is what T and U were fitted as functions of.  kfit.model has no
switch for Z, so kfit.model is wrapped here (no file of the fit library is edited or replaced).

  V7   modelcov.py's last variant: new J/psi table, no floors, measured charge variance, template dispersion,
       J/psi model terms (sampling, derivative noise, weight choice)
  V8a  V7 with the weighted Z table
  V8   V8a with the Z model's sampling error and derivative-table noise in the Z window rows
       (zt_extras.json -> cells, even_odd); no weight term for Z (the errors of T and U are not propagated)
Probe, sandbox; the baseline kbase1.json is not touched.

Known answer, written before the run (2026-12-03):
  K0  V7 through this script: chi2 593.637 to 1e-3 (modelcov.json).
Predictions (probability):
  N1 (0.6)  V8a: the five Z mean rows' chi2 between 3 and 14.
  N2 (0.6)  V8: the Z mean rows below 1.2 per row.
  N3 (0.6)  V8: the Z charge rows between 1.5 and 3.0 per row.
  N4 (0.5)  V8: total chi2 between 560 and 590.
  N5 (0.6)  V8: rho of a_g0 and of a_g1 between 0.03 and 0.06.
  N6 (0.5)  V8: both eps within 1.2 prior widths of zero.
usage: python -B rebuild2.py -> rebuild2.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modelcov as MC  # noqa: E402  (installs the wrappers of window_cov and sd_of)

JR, CB, KC, K1, KB, KF, RES = MC.JR, MC.CB, MC.KC, MC.K1, MC.KB, MC.KF, MC.RES
ZDIR = os.path.join(os.path.dirname(HERE), "2026-12-03_z_table_weighted")
ZEX = json.load(open(os.path.join(ZDIR, "zt_extras.json"), encoding="utf-8"))
MODEL_ORIG = KF.model
ZSW = {"weighted": False}


def model(res):
    if res == RES[0] and ZSW["weighted"]:
        t0 = json.load(open(os.path.join(ZDIR, "zt_theta0.json"), encoding="utf-8"))["cells"][res]["moments"]
        th = json.load(open(os.path.join(ZDIR, "zt_ktheta.json"), encoding="utf-8"))["res"][res]["d"]
        base, der, S = {}, {}, {}
        for c in KF.CELLS[res]:
            b = t0[str(c)]
            base[c] = {"n": b["n"], "fw": b["fw"], "mean": b["mean"], "var": b["var"], "charge": b["charge"]}
            S[c] = b["n"] / b["fw"]
            der[c] = {k: th[str(k)][str(c)] for k in range(12)}
        return base, der, S
    return MODEL_ORIG(res)


KF.model = model


def z_cov(c, theta):
    M = np.zeros((4, 4))
    s = ZEX["cells"][str(c)]
    M[1, 1] += (s["err_mean_MeV"] * 1e-3) ** 2
    M[2, 2] += s["err_var"] ** 2
    M[3, 3] += s["err_charge"] ** 2
    for j, q in enumerate(MC.QTY):
        for k, nm in enumerate(KF.NAMES):
            e = ZEX["even_odd"][nm][q][str(c)]
            M[j + 1, j + 1] += theta[k] ** 2 * (0.5 * (e["even"] - e["odd"])) ** 2
    return M


def run(x0, weighted, zterms):
    os.environ["KF_J_MODEL"] = JR.TABLE
    ZSW["weighted"] = weighted
    for r in RES:
        KF.MEAN_FLOOR[r] = 0.0
    ctx = K1.context(prior_once=True)
    MC.RHO.clear()
    for res in RES:
        for k in range(len(KF.CELLS[res])):
            rec = ctx[res]["recs"][k]
            MC.RHO[id(rec)] = max(1.0, MC.dispersion(rec))
    MC.SW["rho"] = True
    x = x0
    for _ in range(2):
        KC.TABLE.clear()
        KC.MODE["on"] = False
        MC.SW["model"] = False
        KC.measured(ctx, x)
        KC.MODE["on"] = True
        MC.MTAB.clear()
        for k, c in enumerate(KF.CELLS[RES[1]]):
            MC.MTAB[id(ctx[RES[1]]["recs"][k])] = MC.model_cov(c, x[:12], ("sampling", "derivative", "weight"))
        if zterms:
            for k, c in enumerate(KF.CELLS[RES[0]]):
                MC.MTAB[id(ctx[RES[0]]["recs"][k])] = z_cov(c, x[:12])
        MC.SW["model"] = True
        KB.refreeze(x, ctx)
        o = K1.two_pass(x, ctx)
        x = o["x2"]
    r = KB.r_of(x, ctx)
    b, n = CB.blocks(ctx)
    KC.MODE["on"] = False
    MC.SW["model"] = MC.SW["rho"] = False
    ZSW["weighted"] = False
    return {"chi2": float(r @ r), "nrow": int(n), "ndf": int(n - x.size), "iters": o["iters"],
            "theta": x[:12].tolist(), "sigma": o["sigma"][:12].tolist(), "par": x.tolist(),
            "cov_theta": np.asarray(o["cov"])[:12, :12].tolist(),
            "blocks": {k: [float(r[v] @ r[v]), len(v)] for k, v in b.items()},
            "rows": {k: r[b[k]].tolist() for k in ("Z mean", "Z variance", "Z charge", "J mean", "J variance",
                                                   "J charge")}}


def main():
    kj = json.load(open(os.path.join(JR.FIT, "kjoint.json"), encoding="utf-8"))
    kb1 = json.load(open(os.path.join(JR.FIT, "kbase1.json"), encoding="utf-8"))
    ref = json.load(open(os.path.join(HERE, "modelcov.json"), encoding="utf-8"))["variants"]["V7"]
    x0 = np.array(kj["par"], float)
    prior = np.array(KF.PRIOR, float)
    th0, sg0 = np.array(kb1["theta"]), np.array(kb1["sigma"][:12])
    tier = lambda v: "data" if v <= 0.316 else ("prior" if v >= 0.949 else "partial")
    out = {"names": list(KF.NAMES), "baseline_kbase1": {"theta": th0.tolist(), "sigma": sg0.tolist()},
           "variants": {}}
    for tag, w, zt in (("V7", False, False), ("V8a", True, False), ("V8", True, True)):
        o = run(x0, w, zt)
        th, sg = np.array(o["theta"]), np.array(o["sigma"])
        o.update({"rho": (sg / prior).tolist(), "tier": [tier(v) for v in sg / prior],
                  "theta_over_prior": (th / prior).tolist(),
                  "move_over_baseline_sigma": ((th - th0) / sg0).tolist(),
                  "sigma_over_baseline": (sg / sg0).tolist()})
        out["variants"][tag] = o
        bl = o["blocks"]
        print("%s chi2 %.3f / %d | per row: Zc %.2f Jc %.2f | Zmean %.2f Jmean %.2f | Zvar %.2f Jvar %.2f | Zq %.2f Jq %.2f"
              % (tag, o["chi2"], o["ndf"], *[bl[k][0] / bl[k][1] for k in (
                  "Z control", "J control", "Z mean", "J mean", "Z variance", "J variance", "Z charge", "J charge")]),
              flush=True)
        print("    theta/prior " + " ".join("%+.2f" % v for v in o["theta_over_prior"]), flush=True)
        print("    rho         " + " ".join("%.3f" % v for v in o["rho"]), flush=True)
    v = out["variants"]
    pr = lambda t, k: v[t]["blocks"][k][0] / v[t]["blocks"][k][1]
    out["tests"] = {"K0": bool(abs(v["V7"]["chi2"] - ref["chi2"]) < 1e-3),
                    "N1": bool(3 <= v["V8a"]["blocks"]["Z mean"][0] <= 14),
                    "N2": bool(pr("V8", "Z mean") < 1.2), "N3": bool(1.5 <= pr("V8", "Z charge") <= 3.0),
                    "N4": bool(560 <= v["V8"]["chi2"] <= 590),
                    "N5": bool(all(0.03 <= v["V8"]["rho"][i] <= 0.06 for i in (0, 6))),
                    "N6": bool(all(abs(v["V8"]["theta_over_prior"][i]) < 1.2 for i in (5, 11)))}
    print(out["tests"])
    o = v["V8"]
    print("V8  %-9s %13s %11s %6s %-8s %7s %7s" % ("name", "theta", "sigma", "rho", "tier", "move", "s/s0"))
    for k, nm in enumerate(KF.NAMES):
        print("    %-9s %+13.5e %11.4e %6.3f %-8s %+7.2f %7.3f" % (nm, o["theta"][k], o["sigma"][k], o["rho"][k],
              o["tier"][k], o["move_over_baseline_sigma"][k], o["sigma_over_baseline"][k]))
    for k in ("Z mean", "Z variance", "Z charge", "J mean", "J variance", "J charge"):
        print("    rows %-10s %s" % (k, " ".join("%+.1f" % x for x in o["rows"][k])))
    json.dump(out, open(os.path.join(HERE, "rebuild2.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

"""Several planted errors, not one: how far does each move each class of array?

The upper lines of the comparison rest on a single planted error (variance with n for n - 1).  This run plants
seven more, one at a time, in a copy of literal.py's source, and measures every class of array against the
reference in compare.py's units (configuration P1, tolerance 1e-4, plus the three fixed-point arrays).

Written before the run:
  E-P1  every error that changes the likelihood (A, C, D, F, G) moves r_x0 by more than 1e-6
        (the three correct implementations: at most 2.3e-11).
  E-P2  the forward-difference Jacobian (B) leaves r_x0 and r_xt at rounding and is seen in J x step.
  E-P3  the error in the second pass's denominators (E) leaves all three fixed-point arrays at rounding and is
        seen only in the pass-2 solution and the arrays computed from it.
  E-P4  the error the data cannot exercise (H: dropping max(dc, 1), no control bin has dc < 1) moves nothing.
Output: planted_errors.json.  Label: probe, my check.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import literal  # noqa: E402

ERRORS = [
    ("A variance with n for n - 1", "/ (n - 1.0)", "/ n"),
    ("B forward difference for central", "(resid(xp, K, cfg, sd) - resid(xm, K, cfg, sd)) / (2 * h[j])",
     "(resid(xp, K, cfg, sd) - resid(x, K, cfg, sd)) / h[j]"),
    ("C tail row scaled by N_m, not N_m0", 'max(K.s["tail_sigma"] * float(K.g(r, c, "N_m0")), 1.0)',
     'max(K.s["tail_sigma"] * float(N_m), 1.0)'),
    ("D variance without the between-component term", " + B * (bm - mean) ** 2", ""),
    ("E pass-2 denominators from data counts", "lst.append(np.sqrt(np.maximum(mu, 1.0) +",
     'lst.append(np.sqrt(np.maximum(K.g(r, c, "dc"), 1.0) +'),
    ("F charge without the background's", "chg = (N_w * q_m + Q) / n", "chg = (N_w * q_m) / n"),
    ("G background mean without m_res", "mb = mu_b + m_res", "mb = mu_b"),
    ("H no max(dc, 1) in the pass-1 denominator", "np.sqrt(np.maximum(dc, 1.0) +", "np.sqrt(dc +"),
]


def run(ns, K, ref):
    x0, xt = K.a["x0"], K.a["x_test"]
    h = literal.steps(x0, K)
    out = {}
    r0, rt, J = ns["resid"](x0, K, "P2"), ns["resid"](xt, K, "P2"), ns["jac"](x0, K, "P2")
    out["r_x0"] = float(np.max(np.abs(r0 - ref["r_x0"]) / np.maximum(np.abs(ref["r_x0"]), 1.0)))
    out["r_xt"] = float(np.max(np.abs(rt - ref["r_xt"]) / np.maximum(np.abs(ref["r_xt"]), 1.0)))
    dJ = np.abs(J - ref["J_x0"])
    out["J_colmax"] = float(np.max(dJ / np.max(np.abs(ref["J_x0"]), axis=0)))
    out["J_step"] = float(np.max(dJ * h[None, :]))
    p = "P1_tight_"
    x1, _ = ns["gn"](x0, K, "P1", 1e-4)
    sd = ns["sd_at"](x1, K)
    x2, _ = ns["gn"](x1, K, "P1", 1e-4, sd)
    r2 = ns["resid"](x2, K, "P1", sd)
    J2 = ns["jac"](x2, K, "P1", sd)
    cov = ns["scaled_inverse"](J2.T @ J2)
    s = ref[p + "sigma"]
    out["x1"] = float(np.max(np.abs(x1 - ref[p + "x1"]) / s))
    out["x2"] = float(np.max(np.abs(x2 - ref[p + "x2"]) / s))
    out["r2"] = float(np.max(np.abs(r2 - ref[p + "r2"])))
    out["chi2"] = float(abs(r2 @ r2 - ref[p + "chi2"][1]))
    out["sigma"] = float(np.max(np.abs(np.sqrt(np.diag(cov)) - s) / s))
    out["cov"] = float(np.max(np.abs(cov[:12, :12] - ref[p + "cov_theta"]) / np.outer(s[:12], s[:12])))
    sdv = np.concatenate([np.concatenate(sd[r]) for r in K.res])
    out["sd"] = float(np.max(np.abs(sdv - ref[p + "sd"]) / ref[p + "sd"]))
    return out


def main():
    src = open(os.path.join(HERE, "literal.py"), encoding="utf-8").read()
    K = literal.Kit(os.path.join(ROOT, "task_book", "FITREV1_payload"))
    ref = np.load(os.path.join(HERE, "reference.npz"))
    res = {"none (literal.py as it is)": run(vars(literal), K, ref)}
    for name, old, new in ERRORS:
        assert src.count(old) == 1, name
        ns = {"__name__": "planted"}
        exec(compile(src.replace(old, new), "planted", "exec"), ns)
        res[name] = run(ns, K, ref)
    keys = ["r_x0", "r_xt", "J_colmax", "J_step", "x1", "x2", "r2", "chi2", "sigma", "cov", "sd"]
    print("%-46s" % "" + " ".join("%8s" % k for k in keys))
    for name, o in res.items():
        print("%-46s" % name + " ".join("%8.1e" % o[k] for k in keys))
    like = [n for n, _, _ in ERRORS if n[0] in "ACDFG"]
    P = {"E-P1": bool(all(res[n]["r_x0"] > 1e-6 for n in like)),
         "E-P2": bool(res[ERRORS[1][0]]["r_x0"] < 1e-9 and res[ERRORS[1][0]]["J_step"] > 100 * 5.9e-11),
         "E-P3": bool(max(res[ERRORS[4][0]][k] for k in ("r_x0", "r_xt")) < 1e-9
                      and res[ERRORS[4][0]]["J_step"] < 1e-9 and res[ERRORS[4][0]]["x2"] > 2.5e-5),
         "E-P4": bool(max(res[ERRORS[7][0]].values()) < 3e-5)}
    print(P)
    json.dump({"units": "as compare.py; J_step in residual units", "results": res, "predictions": P},
              open(os.path.join(HERE, "planted_errors.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

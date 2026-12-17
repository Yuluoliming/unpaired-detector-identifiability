# -*- coding: utf-8 -*-
"""Does the resolution stretch depend on pT?  kappa split by pT class inside the twelve-parameter fit (probe; CPU)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: on the baseline kbase4.json (fit Vq of probes/2026-12-04_twelve_parameters_under_the_rule) the Z variance rows
get the width they ask for through c_g0 = -5.0e-3, which the phi-binned rows of 2026-12-03 exclude as a harmonic
((-0.9 +- 0.6)e-4).  With c = s = 0 (fit Vzh) those rows stand at +3.0 +0.8 +2.0 +1.2 -0.1.  One candidate: the
resolution stretch kappa is larger at the Z's pT than at the J/psi's, and kappa_g0 is fixed by the J/psi (share 0.99).

What is done: the family is kept, the harmonics are switched off (c = s = 0 in the model), and the four slots of
the parameter vector that carried them are used for differences of kappa between classes of pairs:

  slot    index   means                                                        acts on
  c_g0    2       dZ0 = A0 * slot : kappa of muons with |eta| < 1.2            the five Z cells
  c_g1    8       dZ1 = A1 * slot : kappa of muons with |eta| >= 1.2           the five Z cells
  s_g0    3       dH0 = A0 * slot : kappa, |eta| < 1.2                         J/psi cells 3, 8, 13, 18 (mean pT 15-40)
  s_g1    9       dH1 = A1 * slot : kappa, |eta| >= 1.2                        J/psi cells 3, 8, 13, 18

so kappa_g0, kappa_g1 themselves are the stretch of the J/psi cells 2, 7, 12, 17 (mean pT of the two muons 8-15 GeV).
A0 = 50 and A1 = 12.5 turn the slots' prior rows (2e-3 and 8e-3) into priors of width 0.1 on each difference, twenty
times the precision with which the data fix kappa: the prior does not act.  A slot that a variant does not use has no
lever and goes to its prior's centre, zero.

Variants: none (must give back Vzh: known answer), Z, H, ZH, and ZH with A doubled (does the prior act?).
Why this choice and not new parameters: the fit library's parameter vector has a fixed length; the four slots are free
once the harmonics are off, and nothing of the likelihood is touched.  What it costs: the harmonics and the split
cannot be free in the same fit.

Known answers, written before the run (2026-12-04):
  KS0  variant none: chi2 within 0.01 of kbase4_Vzh.json's and the eight (a, kappa, d, eps) within 2e-3 of an error.
  KS1  variant ZH with A doubled: each of the four differences moves by less than 0.1 of its error.
Predictions, written before the run (probabilities are mine):
  PK1 (0.7)  variant Z: dZ0 is positive and more than 2 of its errors from zero.
  PK2 (0.5)  variant Z: dZ0 lies between +0.02 and +0.08.
  PK3 (0.6)  variant Z: chi2 is within 6 of the baseline's (515.99): two differences do what the amplitude did.
  PK4 (0.6)  variant H: dH0 is positive and more than 2 of its errors from zero (the window scan of 2026-12-03 read
             the 15-40 GeV cells higher by 0.022 to 0.028).
  PK5 (0.5)  variant ZH: dZ0 > dH0 > 0: at |eta| < 1.2 the stretch rises with pT over the three classes.
  PK6 (0.5)  variant ZH: dH1 is positive by more than 2 errors and dZ1 is within 2 errors of zero.
usage: python -B rn_kappa_split.py -> rn_kappa_split.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(os.path.dirname(HERE), "2026-12-04_twelve_parameters_under_the_rule")
sys.path.insert(0, TP)
import fitv4 as F  # noqa: E402

kb = F.configure_from(os.path.join(TP, "kbase4.json"))
vzh = json.load(open(os.path.join(TP, "kbase4_Vzh.json"), encoding="utf-8"))
KF, NAMES = F.KF, list(F.NAMES)
EIGHT, HI = (0, 1, 4, 5, 6, 7, 10, 11), (3, 8, 13, 18)
SW = {"Z": False, "H": False, "A": (50.0, 12.5)}
inner = KF.model_moments


def split(theta, res, base, der, S):
    t = np.array(theta, float).copy()
    a0, a1 = SW["A"]
    dz0, dh0, dz1, dh1 = a0 * t[2], a0 * t[3], a1 * t[8], a1 * t[9]
    t[[2, 3, 8, 9]] = 0.0
    if res == F.RES[0]:
        if SW["Z"]:
            t[1] += dz0
            t[7] += dz1
        return inner(t, res, base, der, S)
    out = inner(t, res, base, der, S)
    if SW["H"]:
        th = t.copy()
        th[1] += dh0
        th[7] += dh1
        hi = inner(th, res, base, der, S)
        for k in range(4):                      # share, mean, variance, charge; the fifth return is left as it is
            for c in HI:
                out[k][c] = hi[k][c]
    return out


KF.model_moments = split
x0 = np.array(kb["par"], float)
x0[[2, 3, 8, 9]] = 0.0
runs = {}
for name, z, h, A in (("none", False, False, (50.0, 12.5)), ("Z", True, False, (50.0, 12.5)), ("H", False, True, (50.0, 12.5)),
                      ("ZH", True, True, (50.0, 12.5)), ("ZH_A2", True, True, (100.0, 25.0))):
    SW.update({"Z": z, "H": h, "A": A})
    o, ctx = F.fit(x0)
    th, C = np.array(o["theta"], float), np.array(o["cov"], float)
    sg = np.sqrt(np.diag(C))[:12]
    amp = np.array([A[0], A[0], A[1], A[1]])
    idx = [2, 3, 8, 9]                           # dZ0, dH0, dZ1, dH1
    d = amp * th[idx]
    ed = amp * sg[idx]
    kap = {}
    for g, (ik, iz, ih, a) in (("g0", (1, 2, 3, A[0])), ("g1", (7, 8, 9, A[1]))):
        kz = th[ik] + (a * th[iz] if z else 0.0)
        kh = th[ik] + (a * th[ih] if h else 0.0)
        ez = np.sqrt(C[ik, ik] + (a * a * C[iz, iz] + 2 * a * C[ik, iz] if z else 0.0))
        eh = np.sqrt(C[ik, ik] + (a * a * C[ih, ih] + 2 * a * C[ik, ih] if h else 0.0))
        kap[g] = {"J_8_15": [float(th[ik]), float(sg[ik])], "J_15_40": [float(kh), float(eh)], "Z": [float(kz), float(ez)]}
    rows = {k: np.array(o["r"])[o["rows"][k]].tolist() for k in ("Z mean", "Z variance", "Z charge", "J mean", "J variance", "J charge")}
    runs[name] = {"Z": z, "H": h, "A": list(A), "chi2": float(o["chi2"]), "theta": th.tolist(), "sigma": sg.tolist(),
                  "d": dict(zip(("dZ0", "dH0", "dZ1", "dH1"), [[float(v), float(e)] for v, e in zip(d, ed)])), "kappa": kap, "rows": rows,
                  "blocks": o["blocks"]}
    ss = lambda k: float(np.dot(rows[k], rows[k]))
    print("%-6s chi2 %8.3f  dZ0 %+.4f+-%.4f  dH0 %+.4f+-%.4f  dZ1 %+.4f+-%.4f  dH1 %+.4f+-%.4f   kappa_g0 %.4f kappa_g1 %.4f   Zvar %.1f Jvar %.1f Jmean %.1f Zmean %.1f"
          % (name, o["chi2"], d[0], ed[0], d[1], ed[1], d[2], ed[2], d[3], ed[3], th[1], th[7], ss("Z variance"), ss("J variance"), ss("J mean"), ss("Z mean")), flush=True)
    print("       Z variance rows " + " ".join("%+.1f" % v for v in rows["Z variance"]) + "   J variance rows " + " ".join("%+.1f" % v for v in rows["J variance"]), flush=True)
n, rz, rh, rzh, r2 = (runs[k] for k in ("none", "Z", "H", "ZH", "ZH_A2"))
mv = (np.array(n["theta"]) - np.array(vzh["theta"])) / np.array(vzh["sigma"][:12])
out = {"label": "probe; kappa split by pT class inside the twelve-parameter fit", "baseline": kb.get("adopted_from"), "baseline_chi2": kb["chi2"], "runs": runs,
       "KS0": {"dchi2": n["chi2"] - vzh["chi2"], "largest_move_of_the_eight": float(np.max(np.abs(mv[list(EIGHT)]))),
               "pass": bool(abs(n["chi2"] - vzh["chi2"]) < 0.01 and np.max(np.abs(mv[list(EIGHT)])) < 2e-3)},
       "KS1": {"moves_in_errors": {k: (r2["d"][k][0] - rzh["d"][k][0]) / rzh["d"][k][1] for k in rzh["d"]}},
       "PK1": {"dZ0": rz["d"]["dZ0"], "hit": bool(rz["d"]["dZ0"][0] > 2 * rz["d"]["dZ0"][1])},
       "PK2": {"dZ0": rz["d"]["dZ0"][0], "hit": bool(0.02 <= rz["d"]["dZ0"][0] <= 0.08)},
       "PK3": {"chi2": rz["chi2"], "against_baseline": rz["chi2"] - kb["chi2"], "hit": bool(abs(rz["chi2"] - kb["chi2"]) <= 6)},
       "PK4": {"dH0": rh["d"]["dH0"], "hit": bool(rh["d"]["dH0"][0] > 2 * rh["d"]["dH0"][1])},
       "PK5": {"dZ0": rzh["d"]["dZ0"], "dH0": rzh["d"]["dH0"], "hit": bool(rzh["d"]["dZ0"][0] > rzh["d"]["dH0"][0] > 0)},
       "PK6": {"dH1": rzh["d"]["dH1"], "dZ1": rzh["d"]["dZ1"],
               "hit": bool(rzh["d"]["dH1"][0] > 2 * rzh["d"]["dH1"][1] and abs(rzh["d"]["dZ1"][0]) < 2 * rzh["d"]["dZ1"][1])}}
out["KS1"]["pass"] = bool(max(abs(v) for v in out["KS1"]["moves_in_errors"].values()) < 0.1)
for k in ("KS0", "KS1", "PK1", "PK2", "PK3", "PK4", "PK5", "PK6"):
    print(k, json.dumps(out[k]))
json.dump(out, open(os.path.join(HERE, "rn_kappa_split.json"), "w", encoding="utf-8"), indent=1)

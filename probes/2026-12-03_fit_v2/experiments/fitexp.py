# -*- coding: utf-8 -*-
"""Fit experiments on the rows of kbase2 that do not close (Ziqing, 2026-12-03: "然后做拟合实验").

kbase2's chi2 is 566.9 on 496 degrees of freedom; the excess sits in 24 J/psi rows: variance (29.7 over 8 rows,
cell 3 alone 17), charge (20.6, all eight negative), mean (15.8).  Three kinds of experiment, all through fitv2,
start = kbase2.json's solution, nothing edited (kbase.r_of and kfit.model_moments are wrapped in this process):

  X1  leave a block of rows out (their residuals are set to zero, so they carry no information):
      a  the variance row of J/psi cell 3;  b  all eight J/psi variance rows;
      c  all eight J/psi charge rows;       d  all eight J/psi mean rows.
  X2  one constant q0 added to the J/psi model's mean charge in all eight cells, scanned.
  X3  the J/psi model's variance scaled by (1 + f) in cells 2, 3 (|eta| 0 to 0.6) and by (1 - f) in cells 7, 8
      (|eta| 0.6 to 1.2), scanned: the two |eta| rows that share kappa_g0 pulled apart.
X2 and X3 are diagnostics of where the model would have to move; they are not fits to be adopted.
Probe, sandbox.

Written before the run (2026-12-03):
  K0        no change: chi2 566.925 to 1e-3 (kbase2.json).
  Q1 (0.7)  X1a lowers chi2 by 12 to 22 and moves kappa_g0 by less than one sigma.
  Q2 (0.6)  X1b: sigma(kappa_g0) and sigma(kappa_g1) grow by a factor 3 or more; chi2 per degree of freedom of
            what is left is below 1.10.
  Q3 (0.6)  X2: the best q0 is between -2e-4 and -0.5e-4 and lowers chi2 by 8 to 20.
  Q4 (0.5)  X3: the best f is between +0.5 and +1.5 per cent and lowers chi2 by 10 to 25.
  Q5 (0.5)  X1d: both eps errors grow by 1.5 or more; a_g0 moves by less than 0.5 sigma.
Changed after the first run (kept as fitexp_run1_two_cycle_baseline.json): K0 failed, 567.51 against 566.925.
The stored baseline was two freeze cycles, 0.10 sigma short of the cycle's fixed point; the baseline was
redefined at the fixed point (kbase2.json, chi2 567.534) and this script rerun on it.  K0 now reads: chi2 equals
kbase2.json's to 0.01.  The predictions Q1 to Q5 stand as written.  One change to the scan, made after seeing the
first run: X3's minimum lay beyond the scanned range (f = 0.03), so f = 0.04, 0.05, 0.06 are added.
usage: python -B fitexp.py -> fitexp.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fitv2 as F  # noqa: E402

KB, KF, RES = F.KB, F.KF, F.RES
R_ORIG, MM_ORIG = KB.r_of, KF.model_moments
STATE = {"mask": None, "q0": 0.0, "f": 0.0}
JCELLS = list(KF.CELLS[RES[1]])


def r_of(x, ctx):
    r = R_ORIG(x, ctx)
    if STATE["mask"] is not None:
        r = r.copy()
        r[STATE["mask"]] = 0.0
    return r


def model_moments(theta, res, base, der, S):
    fw, mean, var, chg, m = MM_ORIG(theta, res, base, der, S)
    if res == RES[1]:
        if STATE["q0"]:
            chg = {c: chg[c] + STATE["q0"] for c in chg}
        if STATE["f"]:
            var = dict(var)
            for c in (2, 3):
                var[c] = var[c] * (1.0 + STATE["f"])
            for c in (7, 8):
                var[c] = var[c] * (1.0 - STATE["f"])
    return fw, mean, var, chg, m


KB.r_of = r_of
KF.model_moments = model_moments


def one(x0, mask_rows=None, q0=0.0, f=0.0):
    ctx = F.new_context()
    STATE.update(mask=None, q0=q0, f=f)
    if mask_rows:
        b, n = F.blocks(ctx)
        idx = []
        for blk, cells in mask_rows:
            rows = b[blk]
            idx += rows if cells is None else [rows[JCELLS.index(c)] for c in cells]
        STATE["mask"] = np.array(sorted(idx))
    o, ctx = F.fit(x0, ctx=ctx)
    nd = 0 if STATE["mask"] is None else int(STATE["mask"].size)
    res = {"chi2": o["chi2"], "ndf": o["ndf"] - nd, "theta": o["theta"].tolist(), "sigma": o["sigma"][:12].tolist(),
           "blocks": {k: v[0] for k, v in o["blocks"].items()},
           "rows": {k: o["r"][o["rows"][k]].tolist() for k in ("J mean", "J variance", "J charge", "Z charge")}}
    STATE.update(mask=None, q0=0.0, f=0.0)
    return res


def parabola(xs, ys):
    c = np.polyfit(xs, ys, 2)
    x0 = -c[1] / (2 * c[0])
    return float(x0), float(np.polyval(c, x0)), float(1.0 / np.sqrt(c[0])) if c[0] > 0 else float("nan")


def main():
    kb = json.load(open(os.path.join(os.path.dirname(HERE), "kbase2.json"), encoding="utf-8"))
    x0 = np.array(kb["par"], float)
    th0, sg0 = np.array(kb["theta"]), np.array(kb["sigma"][:12])
    out = {"names": F.NAMES, "baseline_chi2": kb["chi2"]}
    base = one(x0)
    out["base"] = base
    print("K0 chi2 %.4f (kbase2 %.4f)" % (base["chi2"], kb["chi2"]), flush=True)

    def show(tag, r):
        mv = (np.array(r["theta"]) - th0) / sg0
        sr = np.array(r["sigma"]) / sg0
        print("%-34s chi2 %8.3f / %d (%.3f)  dchi2 %+7.2f" % (tag, r["chi2"], r["ndf"], r["chi2"] / r["ndf"],
                                                              r["chi2"] - base["chi2"]), flush=True)
        print("      move  " + " ".join("%+.2f" % v for v in mv), flush=True)
        print("      s/s0  " + " ".join("%.2f" % v for v in sr), flush=True)
        r["move"], r["sigma_ratio"] = mv.tolist(), sr.tolist()

    X1 = {"a cell 3 variance row": [("J variance", [3])], "b all J/psi variance rows": [("J variance", None)],
          "c all J/psi charge rows": [("J charge", None)], "d all J/psi mean rows": [("J mean", None)]}
    out["X1"] = {}
    for tag, m in X1.items():
        out["X1"][tag] = one(x0, mask_rows=m)
        show("X1" + tag, out["X1"][tag])
    qs = [0.0, -0.5e-4, -1.0e-4, -1.5e-4, -2.0e-4, -3.0e-4]
    out["X2"] = {"q0": qs, "runs": [one(x0, q0=q) for q in qs]}
    chi = [r["chi2"] for r in out["X2"]["runs"]]
    out["X2"]["best"] = parabola(qs, chi)
    print("X2 q0 scan  " + " ".join("%+.1e:%.2f" % (q, c) for q, c in zip(qs, chi)), flush=True)
    print("   best q0 %.3e  chi2 %.3f  (dchi2 %+.2f)  width %.2e" % (*out["X2"]["best"][:2],
          out["X2"]["best"][1] - base["chi2"], out["X2"]["best"][2]), flush=True)
    fs = [0.0, 0.005, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050, 0.060, -0.010]
    out["X3"] = {"f": fs, "runs": [one(x0, f=f) for f in fs]}
    chi = [r["chi2"] for r in out["X3"]["runs"]]
    out["X3"]["best"] = parabola(fs, chi)
    print("X3 f scan   " + " ".join("%+.3f:%.2f" % (q, c) for q, c in zip(fs, chi)), flush=True)
    print("   best f %.4f  chi2 %.3f  (dchi2 %+.2f)  width %.4f" % (*out["X3"]["best"][:2],
          out["X3"]["best"][1] - base["chi2"], out["X3"]["best"][2]), flush=True)
    for k, lab in ((2, "X2 at q0 = -1.5e-4"),):
        pass
    a, b, d = out["X1"]["a cell 3 variance row"], out["X1"]["b all J/psi variance rows"], out["X1"]["d all J/psi mean rows"]
    out["tests"] = {
        "K0": bool(abs(base["chi2"] - kb["chi2"]) < 1e-2),
        "Q1": bool(12 <= base["chi2"] - a["chi2"] <= 22 and abs(a["move"][1]) < 1.0),
        "Q2": bool(b["sigma_ratio"][1] >= 3 and b["sigma_ratio"][7] >= 3 and b["chi2"] / b["ndf"] < 1.10),
        "Q3": bool(-2e-4 <= out["X2"]["best"][0] <= -0.5e-4 and 8 <= base["chi2"] - out["X2"]["best"][1] <= 20),
        "Q4": bool(0.005 <= out["X3"]["best"][0] <= 0.015 and 10 <= base["chi2"] - out["X3"]["best"][1] <= 25),
        "Q5": bool(d["sigma_ratio"][5] >= 1.5 and d["sigma_ratio"][11] >= 1.5 and abs(d["move"][0]) < 0.5)}
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "fitexp.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""The four harmonic parameters held at the values that the phi-binned rows give (probe; CPU).

Label: probe; my check (Fable), no second implementation.  Sandbox numbers, not results.
Why: the statistics of the data-stage fit are summed over phi, so they respond to c, s at second order only.  The
baseline Vq (kbase4.json) lets the fit move them and gets c_g0 = -5.0e-3; the phi-binned rows of 2026-12-03
(probes/2026-12-03_phi_binning/phi_analysis.json, fit "all mean+charge"), which see the harmonics at first order,
give c_g0 = (-0.9 +- 0.6)e-4.  Here the model is the one of Vq (tables at c = s = 0 plus the quadratic form), the
four are held at given values, and the other eight are fitted:

  zero   c = s = 0                    must give back the stored fit Vzh (known answer KP0)
  phi    the phi rows' four values    the question: do the eight care?
  vq     Vq's own four values         control: the eight must come out near Vq's (the form is the same model)

Known answer and predictions written before the run: PREDICTIONS_RERUN_ON_VZH.md (KP0, PH1, PH2, PH3).
usage: python -B tp_hold_phi.py -> tp_hold_phi.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402

FOUR = [2, 3, 8, 9]
EIGHT = [0, 1, 4, 5, 6, 7, 10, 11]
kq = F.configure_from(os.path.join(HERE, "kbase4.json"))
assert F.CFG.get("quadratic") and not F.CFG.get("held")
kz = json.load(open(os.path.join(HERE, "kbase4_Vzh.json"), encoding="utf-8"))
ph = json.load(open(os.path.join(F.PROBES, "2026-12-03_phi_binning", "phi_analysis.json"), encoding="utf-8"))["fits"]["all mean+charge"]
SETS = {"zero": np.zeros(4), "phi": np.array(ph["theta"], float), "vq": np.array(kq["theta"], float)[FOUR]}
SW = {"v": SETS["zero"]}
mm = F.KF.model_moments


def held(theta, *a, **k):
    t = np.array(theta, float).copy()
    t[FOUR] = SW["v"]
    return mm(t, *a, **k)


F.KF.model_moments = held  # the rows' model covariances already ignore the four in this configuration
thz, sgz = np.array(kz["theta"], float), np.array(kz["sigma"][:12], float)
thq, sgq = np.array(kq["theta"], float), np.array(kq["sigma"][:12], float)
runs = {}
for name in ("zero", "phi", "vq"):
    SW["v"] = SETS[name]
    o, _ = F.fit(np.array(kz["par"], float), ctx=F.new_context())
    th, sg = np.array(o["theta"], float), np.array(o["sigma"][:12], float)
    rows = {k: np.array(o["r"])[o["rows"][k]].tolist() for k in ("Z mean", "Z variance", "Z charge", "J mean", "J variance", "J charge")}
    runs[name] = {"held_at": SETS[name].tolist(), "chi2": float(o["chi2"]), "theta": th.tolist(), "sigma": sg.tolist(), "rows": rows, "blocks": o["blocks"],
                  "move_vs_Vzh": ((th - thz) / sgz).tolist(), "move_vs_Vq": ((th - thq) / sgq).tolist()}
    ss = lambda k: float(np.dot(rows[k], rows[k]))
    print("%-5s chi2 %9.4f (vs Vzh %+8.4f, vs Vq %+8.4f)  Zvar %5.1f  Zmean %5.1f  Zchg %5.1f  Jvar %5.1f  Jmean %5.1f  Jchg %5.1f"
          % (name, o["chi2"], o["chi2"] - kz["chi2"], o["chi2"] - kq["chi2"], ss("Z variance"), ss("Z mean"), ss("Z charge"), ss("J variance"), ss("J mean"), ss("J charge")), flush=True)
    print("      Z variance rows " + " ".join("%+.1f" % v for v in rows["Z variance"]), flush=True)
    print("      the eight vs Vzh: " + " ".join("%s %+.2f" % (F.NAMES[i], (th[i] - thz[i]) / sgz[i]) for i in EIGHT), flush=True)
    print("      the eight vs Vq : " + " ".join("%s %+.2f" % (F.NAMES[i], (th[i] - thq[i]) / sgq[i]) for i in EIGHT), flush=True)
z, p, q = runs["zero"], runs["phi"], runs["vq"]
mz = np.array(z["move_vs_Vzh"])[EIGHT]
mp = np.array(p["move_vs_Vzh"])[EIGHT]
zv = float(np.dot(p["rows"]["Z variance"], p["rows"]["Z variance"]))
out = {"label": "probe; the four harmonic parameters held at given values in the model of Vq", "names": list(F.NAMES), "phi_rows_fit": "all mean+charge",
       "phi_rows_theta": ph["theta"], "phi_rows_sigma": ph["sigma"], "runs": runs,
       "KP0": {"dchi2": z["chi2"] - kz["chi2"], "largest_move_of_the_eight": float(np.max(np.abs(mz))),
               "pass": bool(abs(z["chi2"] - kz["chi2"]) < 1e-2 and np.max(np.abs(mz)) < 1e-3)},
       "PH1": {"largest_move_of_the_eight": float(np.max(np.abs(mp))), "of": F.NAMES[EIGHT[int(np.argmax(np.abs(mp)))]], "hit": bool(np.max(np.abs(mp)) <= 0.5)},
       "PH2": {"dchi2_vs_Vzh": p["chi2"] - kz["chi2"], "hit": bool(-8.0 <= p["chi2"] - kz["chi2"] <= 4.0)},
       "PH3": {"Z_variance_rows_sum_of_squares": zv, "hit": bool(zv >= 10.0)},
       "control_vq": {"dchi2_vs_Vq": q["chi2"] - kq["chi2"], "largest_move_of_the_eight_vs_Vq": float(np.max(np.abs(np.array(q["move_vs_Vq"])[EIGHT])))}}
for key in ("KP0", "PH1", "PH2", "PH3", "control_vq"):
    print(key, json.dumps(out[key]))
json.dump(out, open(os.path.join(HERE, "tp_hold_phi.json"), "w", encoding="utf-8"), indent=1)

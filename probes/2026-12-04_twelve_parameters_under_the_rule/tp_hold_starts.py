# -*- coding: utf-8 -*-
"""Do the fits with the four held depend on where they start? (probe; CPU)

Label: probe; my check (Fable).  tp_hold_phi.py's control "vq" (the four held at Vq's own values, started from Vzh's
parameters) ended 0.48 of an error from Vq in kappa_g1, although Vq's point is a fixed point of that problem by
construction.  Either the freeze cycle has two fixed points or one run stopped early.  Here each of the two held
problems is started from both stored parameter vectors.

Known answer written before the run (2026-12-04):
  KU1  the four held at Vq's values, started from Vq's own parameters: the eight stay within 1e-2 of an error of Vq.
Predictions:
  PU1 (0.6)  the four held at zero, started from Vq's parameters: ends within 0.02 of an error of Vzh in every one
             of the eight (one fixed point).
  PU2 (0.5)  the four held at Vq's values: the two starts end within 0.02 of an error of each other (then the 0.48 of
             tp_hold_phi.py was an early stop and KU1 fails instead).
usage: python -B tp_hold_starts.py -> tp_hold_starts.json
"""
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402
FOUR, EIGHT = [2, 3, 8, 9], [0, 1, 4, 5, 6, 7, 10, 11]
kq = F.configure_from(os.path.join(HERE, "kbase4.json"))
kz = json.load(open(os.path.join(HERE, "kbase4_Vzh.json"), encoding="utf-8"))
SW = {"v": np.zeros(4)}
mm = F.KF.model_moments
def held(theta, *a, **k):
    t = np.array(theta, float).copy(); t[FOUR] = SW["v"]
    return mm(t, *a, **k)
F.KF.model_moments = held
thz, sgz = np.array(kz["theta"], float), np.array(kz["sigma"][:12], float)
thq, sgq = np.array(kq["theta"], float), np.array(kq["sigma"][:12], float)
out = {"names": list(F.NAMES), "runs": {}}
for hold, v in (("zero", np.zeros(4)), ("vq", thq[FOUR])):
    for start, x0 in (("from_Vzh", kz["par"]), ("from_Vq", kq["par"])):
        SW["v"] = v
        o, _ = F.fit(np.array(x0, float), ctx=F.new_context())
        th = np.array(o["theta"], float)
        out["runs"][hold + "." + start] = {"chi2": float(o["chi2"]), "theta": th.tolist(), "vs_Vzh": ((th - thz) / sgz).tolist(), "vs_Vq": ((th - thq) / sgq).tolist(),
                                           "cycles": o.get("cycles"), "last_move": o.get("last_move")}
        print("%-5s %-9s chi2 %9.4f  eight vs Vzh: %s | vs Vq: %s" % (hold, start, o["chi2"], " ".join("%+.3f" % ((th[i] - thz[i]) / sgz[i]) for i in EIGHT),
              " ".join("%+.3f" % ((th[i] - thq[i]) / sgq[i]) for i in EIGHT)), flush=True)
r = out["runs"]
d = lambda a, b: float(np.max(np.abs((np.array(r[a]["theta"]) - np.array(r[b]["theta"]))[EIGHT] / sgq[EIGHT])))
out["KU1"] = {"largest": float(np.max(np.abs(np.array(r["vq.from_Vq"]["vs_Vq"])[EIGHT]))), "pass": bool(np.max(np.abs(np.array(r["vq.from_Vq"]["vs_Vq"])[EIGHT])) < 1e-2)}
out["PU1"] = {"largest": float(np.max(np.abs(np.array(r["zero.from_Vq"]["vs_Vzh"])[EIGHT]))), "hit": bool(np.max(np.abs(np.array(r["zero.from_Vq"]["vs_Vzh"])[EIGHT])) < 0.02)}
out["PU2"] = {"largest_between_starts": d("vq.from_Vzh", "vq.from_Vq"), "hit": bool(d("vq.from_Vzh", "vq.from_Vq") < 0.02)}
print(json.dumps({k: out[k] for k in ("KU1", "PU1", "PU2")}))
print("keys of a fit's output:", sorted(o.keys()))
json.dump(out, open(os.path.join(HERE, "tp_hold_starts.json"), "w", encoding="utf-8"), indent=1)

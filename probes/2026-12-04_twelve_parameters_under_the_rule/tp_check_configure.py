# -*- coding: utf-8 -*-
"""Known answer for fitv4.configure_from after the hold of c, s was moved into it (probe; CPU).

Label: probe; my check (Fable).  A fit configured from a stored file and started at the stored parameters must give
back the stored fit.  One configuration per process, so the file is named by the environment.

Known answer, written before the run (2026-12-04):
  KH1  chi2 within 1e-2 of the stored one, every one of the twelve within 1e-3 of its stored error, the twelve
       errors within 1e-3 relative.  For kbase4_Vzh.json and kbase4_Vfh.json this needs the hold; for kbase4.json
       (Vq) and kbase4_Vf.json it must not have changed.
usage: TP_BASE=kbase4_Vzh.json python -B tp_check_configure.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402

BASE = os.environ.get("TP_BASE", "kbase4_Vzh.json")
kb = F.configure_from(os.path.join(HERE, BASE))
x0, th0, sg0 = np.array(kb["par"], float), np.array(kb["theta"], float), np.array(kb["sigma"][:12], float)
o, _ = F.fit(x0, ctx=F.new_context())
mv = (np.array(o["theta"], float) - th0) / sg0
ds = np.array(o["sigma"][:12], float) / sg0 - 1.0
ok = bool(abs(o["chi2"] - kb["chi2"]) < 1e-2 and np.max(np.abs(mv)) < 1e-3 and np.max(np.abs(ds)) < 1e-3)
out = {"baseline": BASE, "held": bool(F.CFG.get("held", False)), "quadratic": bool(F.CFG.get("quadratic")),
       "chi2": float(o["chi2"]), "chi2_stored": float(kb["chi2"]), "largest_move_in_errors": float(np.max(np.abs(mv))),
       "largest_relative_change_of_an_error": float(np.max(np.abs(ds))), "KH1_pass": ok}
print(json.dumps(out))
tag = os.path.splitext(BASE)[0].replace("kbase4_", "").replace("kbase4", "adopted")
json.dump(out, open(os.path.join(HERE, "tp_check_configure_%s.json" % tag), "w", encoding="utf-8"), indent=1)

# -*- coding: utf-8 -*-
"""My own redo of the largest row of the sub-agent's systematic table: the J/psi window background at 8 per cent
(probe; CPU).  Another implementation than the sub-agent's engine (which adds pairs with the background's moments
to the data's window numbers): here the window-bin counts of the same-sign template of the eight J/psi cells are
multiplied by s = 0.92, 1.00, 1.08 and the fit is run to the fixed point of the freeze cycle (as
probes/2026-12-03_fit_v2/experiments/bgscale.py did on kbase2).  Baseline: the file named by TP_BASE (default
kbase4.json); the sub-agent's table from the folder named by TP_SYST (default systematics_q; when its table is not
there yet only my numbers are written).  Output tp_check_bg_row_<fit>.json.  (First run, on Vf: kept as
tp_check_bg_row_Vf.json.)
Line, written before the run: the two implementations agree when kappa_g0's move at s = 1.08 and 0.92 has the
size of the sub-agent's entry (6.45 statistical errors) to 10 per cent, with opposite signs at the two s.
usage: [TP_BASE=...] [TP_SYST=...] python -B tp_check_bg_row.py -> tp_check_bg_row_<fit>.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402

BASE, SYST = os.environ.get("TP_BASE", "kbase4.json"), os.environ.get("TP_SYST", "systematics_q")
kb = F.configure_from(os.path.join(HERE, BASE))
TAG = kb.get("adopted_from") or os.path.splitext(BASE)[0].replace("kbase4_", "")
x0, th0, sg0 = np.array(kb["par"]), np.array(kb["theta"]), np.array(kb["sigma"][:12])
runs = []
for s in (1.00, 1.08, 0.92):
    ctx = F.new_context()
    keep = [(rec, rec["sw"]) for rec in ctx[F.RES[1]]["recs"]]
    for rec, sw in keep:
        rec["sw"] = np.asarray(sw, float) * s
    o, _ = F.fit(x0, ctx=ctx)
    for rec, sw in keep:
        rec["sw"] = sw
    mv = (o["theta"] - th0) / sg0
    runs.append({"s": s, "chi2": o["chi2"], "move": mv.tolist()})
    print("s %.2f  chi2 %8.3f  move in baseline errors: %s" % (s, o["chi2"], " ".join("%+.2f" % v for v in mv)), flush=True)
ps = os.path.join(HERE, SYST, "ksyst_table2.json")
sub = json.load(open(ps, encoding="utf-8")) if os.path.exists(ps) else {"entries_sigma": {}}
ent = sub["entries_sigma"].get("bg_method")
# the minimum of the parabola through the three chi2 (s = 0.92, 1.00, 1.08) and its width (chi2 rises by 1)
c0, cp, cm = runs[0]["chi2"], runs[1]["chi2"], runs[2]["chi2"]
curv = (cp + cm - 2 * c0) / 0.08 ** 2
smin = 1.0 - (cp - cm) / (2 * 0.08) / curv
scan = {"s_min": smin, "width": (2.0 / curv) ** 0.5 if curv > 0 else None, "depth": c0 - 0.5 * curv * (smin - 1.0) ** 2 - c0 if curv > 0 else None}
mine = 0.5 * (abs(runs[1]["move"][1]) + abs(runs[2]["move"][1]))
out = {"baseline": TAG, "runs": runs, "scan": scan, "sub_agent_entry_kappa_g0": ent[1] if ent else None, "mine_kappa_g0_mean_size": mine,
       "opposite_signs": bool(runs[1]["move"][1] * runs[2]["move"][1] < 0),
       "agree_to_10_percent": bool(ent is not None and abs(mine / ent[1] - 1.0) < 0.10 and runs[1]["move"][1] * runs[2]["move"][1] < 0)}
print({k: v for k, v in out.items() if k != "runs"})
json.dump(out, open(os.path.join(HERE, "tp_check_bg_row_%s.json" % TAG), "w", encoding="utf-8"), indent=1)

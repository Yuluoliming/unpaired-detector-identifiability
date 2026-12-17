# -*- coding: utf-8 -*-
"""Iteration history of the solve 'main_n2.0' (probe; GPU; nothing here is a result).

Why.  The two second implementations of the fine-grid solve (FGREV1, FGREV2) had to turn S2.solve into words, and one of
them asked what happens when all five trials of the step halving fail.  In the reference (ns_step2.solve) the step with
lam = 1/32 is then taken WITHOUT being evaluated, and the objective carried into the next iteration is that of the last
trial (lam = 1/16), not that of the point taken; the chi2 parts returned by the solver would likewise be those of the
last trial.  Whether this branch was ever walked in the solve behind the main readings is in no log (ND.run calls
S2.solve with log = None).  This script reruns main_n2.0 unchanged; the only change is that S2.solve's own log lines and
every value returned by S2.objective are collected.

Known answer (written before the run)
  KH1  the rerun reproduces main_n2.0 of gt_run.json within 1e-6 posterior errors in all 48 readings (the wrapper only
       listens; sums on the GPU differ at the 1e-13 level).  In smoke mode the reference is gt_run_smoke.json.
Predictions (written before the run; probabilities)
  PH-a (0.7)  no iteration of either pass ends with all five trials failed (lam = 1/32).
  PH-b (0.6)  each pass takes between 4 and 25 iterations, and at most 3 iterations of a pass have lam < 1.
  PH-c (0.7)  in each pass the last iteration is accepted at lam = 1 (so the stop is "the full step was small", and the
              point where the loop stops is the point whose objective was evaluated).

usage: [NC_SMOKE=1] python -B gt_run_history.py     -> gt_run_history<_smoke>.json
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gt_run as GR  # noqa: E402

NAME = "history"
S2 = GR.ND.S2
ORIG_SOLVE, ORIG_OBJ = S2.solve, S2.objective
EVENTS = []


def objective(*a, **k):
    r = ORIG_OBJ(*a, **k)
    EVENTS.append(("F", float(r[0])))
    return r


def solve(blocks, data, ell, iters=14, tol=1e-3, log=None):
    EVENTS.append(("solve", None))

    def listen(s):
        EVENTS.append(("log", str(s).strip()))
        if log:
            log(s)
    r = ORIG_SOLVE(blocks, data, ell, iters=iters, tol=tol, log=listen)
    EVENTS.append(("end", int(r[-1])))
    return r


def passes():
    """-> one record per call of S2.solve: the start objective and, per iteration, the trials and the logged line."""
    out, cur, trials = [], None, []
    for kind, v in EVENTS:
        if kind == "solve":
            cur, trials = {"F_start": None, "iterations": [], "objective_calls_after_the_loop": 0, "closed": False}, []
            out.append(cur)
        elif cur is None:
            continue
        elif kind == "F":
            if cur["closed"]:
                cur["objective_calls_after_the_loop"] += 1
            elif cur["F_start"] is None:
                cur["F_start"] = v
            else:
                trials.append(v)
        elif kind == "log":
            m = re.search(r"step factor ([0-9.eE+-]+), largest move ([0-9.eE+-]+) of", v)
            prev = cur["iterations"][-1]["F_carried"] if cur["iterations"] else cur["F_start"]
            acc = bool(len(trials) > 0 and trials[-1] <= prev)
            cur["iterations"].append({"trials": len(trials), "F_trials": list(trials), "F_before": prev, "F_carried": trials[-1] if trials else None,
                                      "accepted": acc, "all_five_failed": bool(len(trials) == 5 and not acc),
                                      "lam": float(m.group(1)) if m else None, "largest_move_of_scale": float(m.group(2)) if m else None})
            trials = []
        elif kind == "end":
            cur["closed"], cur["iterations_returned"] = True, v
    return out


def main():
    base_tag = GR.TAG
    GR.PLAN[NAME] = GR.PLAN["main_n2.0"]
    GR.RUNS[:] = [NAME]
    GR.TAG = base_tag + "_hist"
    S2.solve, S2.objective = solve, objective
    try:
        GR.main()
    except KeyError as e:                                  # the tests block of gt_run.main (needs the main plan's runs)
        print("tests block of gt_run.main skipped (%s is not part of this variant)" % e, flush=True)
    S2.solve, S2.objective = ORIG_SOLVE, ORIG_OBJ
    new = json.load(open(os.path.join(HERE, "gt_run%s_hist.json" % base_tag), encoding="utf-8"))["runs"][NAME]
    ref = json.load(open(os.path.join(HERE, "gt_run%s.json" % base_tag), encoding="utf-8"))["runs"]["main_n2.0"]
    d = (np.array(new["est"]) - np.array(ref["est"])) / np.array(ref["sd"])
    P = passes()
    out = {"label": "probe; the iteration history of main_n2.0; nothing here is a result", "calls_of_the_solver": len(P), "passes": P,
           "largest_difference_to_main_n2.0_in_posterior_errors": float(np.max(np.abs(d[:48])))}
    T = out["tests"] = {}
    T["KH1"] = {"largest_difference_in_posterior_errors": out["largest_difference_to_main_n2.0_in_posterior_errors"],
                "pass": bool(out["largest_difference_to_main_n2.0_in_posterior_errors"] < 1e-6)}
    nfl = [sum(int(i["all_five_failed"]) for i in p["iterations"]) for p in P]
    nit = [len(p["iterations"]) for p in P]
    nh = [sum(int(i["lam"] is not None and i["lam"] < 1.0) for i in p["iterations"]) for p in P]
    last = [bool(p["iterations"] and p["iterations"][-1]["accepted"] and p["iterations"][-1]["lam"] == 1.0) for p in P]
    T["PH-a"] = {"iterations_with_all_five_trials_failed_per_pass": nfl, "hit": bool(sum(nfl) == 0)}
    T["PH-b"] = {"iterations_per_pass": nit, "iterations_with_lam_below_1_per_pass": nh, "hit": bool(all(4 <= n <= 25 for n in nit) and all(h <= 3 for h in nh))}
    T["PH-c"] = {"last_iteration_accepted_at_lam_1_per_pass": last, "hit": bool(all(last))}
    json.dump(out, open(os.path.join(HERE, "gt_run_history%s.json" % base_tag), "w", encoding="utf-8"), indent=1)
    for k, p in enumerate(P):
        print("pass %d: start %.3f ; " % (k + 1, p["F_start"]) + " | ".join("%d: lam %.3g, %d trial(s), move %.3g, F %.4f%s" % (
            j + 1, i["lam"], i["trials"], i["largest_move_of_scale"], i["F_carried"], "" if i["accepted"] else " NOT ACCEPTED") for j, i in enumerate(p["iterations"])), flush=True)
    print("tests: " + json.dumps(T), flush=True)


if __name__ == "__main__":
    main()

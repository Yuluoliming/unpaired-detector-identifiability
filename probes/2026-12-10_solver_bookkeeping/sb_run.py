# -*- coding: utf-8 -*-
"""The nine stored solves of gt_run.py once more, with the solver of sb_solve.py (probe; GPU; data readings are not results).

Label: probe; my check (Fable), no second implementation.
Why.  Ziqing 2026-12-10, item 11 (a): the bookkeeping of the solver is changed (the point taken after five failed
trials is evaluated; every iteration is recorded; the full step at the end point is reported, valve 0.05 posterior
errors), the stop line is not.  This script reruns gt_run.py's plan unchanged in everything else (same chains, pass
weights, data variants, priors, windows, two passes) and writes its own files; gt_run.json and gt_fields.npz stay.

Known answers (written 2026-12-10 before any run of the new solver)
  KB0  sb_solve.readings216() equals vp_worlds.readings() element by element.
  KB1  every run in whose record the five-failed branch is walked nowhere but in the last iteration of a pass
       reproduces the stored run of gt_run<TAG>.json: all 48 estimates within 1e-6 of the stored posterior errors
       (the point taken is the same; sums on the GPU repeat to about 1e-13).  A run where the branch is walked
       earlier may follow another path by construction: reported, not judged.
  KB2  in every run the chi2 parts the solver returns equal the chi2 recomputed at the returned point: each of the six
       parts within 1e-9 (relative).  (The old solver: four of the nine stored runs differ by 1.6e-3 to 1.0e-2.)
  KB3  main_n2.0: both passes repeat the history of gt_run_history<TAG>.json: the same number of iterations, the same
       step factor in each, every trial's objective within 1e-7 (absolute).
  KB4  main_n2.0, pass 2: the full step at the end point is the one a different script measured on 2026-12-09
       (probes/2026-12-09_fgrev1_kit/NOTES_FOR_REVIEW.md), equal after rounding to two figures: full pools 1.6e-3 of
       the prior scale and 1.2e-3 posterior errors of the 48 functionals; smoke pools 6.7e-3 and 6.9e-3.
Predictions (written 2026-12-10 before the full run; probabilities)
  PB1 (0.70)  in none of the nine runs is the five-failed branch walked before the last iteration of a pass, so all
              nine solutions are the stored ones (KB1 applies to all).
  PB2 (0.75)  all nine runs pass the valve: full step at the end point of pass 2 at most 0.05 posterior errors.
  PB3 (0.60)  the four runs whose stored chi2 showed the branch (main_n1.5, main_frozen, kss1.5, kss2.0) have a full
              step at the end point between 0.005 and 0.05 posterior errors; the other five below 0.005.
  PB4 (0.60)  in those four runs the last iteration of pass 2 has all five trials failed, and the objective at the
              point taken is above the objective before that iteration (the step taken went uphill), by less than 5e-3.

Added after the first smoke (2026-12-10; its files are kept as sb_run_smoke_first.*).  Two known answers failed there as
written, both through the references and not through the solver:
  KB1  the stored smoke run "record" was made with an iteration cap of 4 (the cap of the 2026-12-04 smoke it had to be
       compared with), the new one with the cap of 60: 0.113 posterior errors apart.  The check now judges a run only
       against a stored run with the same iteration cap; the others are reported.
  KB3  the history file stores the step factor as it was logged, with three figures (1/32 is stored as 0.0312).  The
       check now rounds the new step factor the same way before comparing.
usage: [NC_SMOKE=1] [GT_RUNS=...] python -B sb_run.py     -> sb_run<_smoke>.json, sb_fields<_smoke>.npz (this folder)
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
sys.path.insert(0, HERE)
sys.path.insert(0, GT)
sys.path.insert(0, os.path.join(PROBES, "2026-12-09_field_validation_sandbox"))
import gt_run as GR  # noqa: E402
import vp_worlds as VW  # noqa: E402
import sb_solve as SB  # noqa: E402

M, FF, ND, SP, G = GR.M, GR.FF, GR.ND, GR.SP, GR.G
S2 = ND.S2
DA = FF.DA
T64, SMOKE, TAG, ITERS = GR.T64, GR.SMOKE, GR.TAG, GR.ITERS
E, SD = GR.E, GR.SD
FLOOR_RUNS = ("main_n1.5", "main_frozen", "kss1.5", "kss2.0")
KB4_REF = {True: (6.7e-3, 6.9e-3), False: (1.6e-3, 1.2e-3)}          # (of the prior scale, posterior errors of the 48 functionals)


def two_figures(v, ref):
    """v equals ref after rounding to two significant figures."""
    return bool(float("%.1e" % v) == float("%.1e" % ref))


def brief(rec):
    its = rec["iterations"]
    return "%d iterations, lam %s%s" % (len(its), " ".join("%.3g" % i["lam"] for i in its),
                                        "" if rec["iterations_with_all_five_trials_failed"] == 0 else " ; five trials failed in iteration(s) %s"
                                        % ",".join(str(k + 1) for k, i in enumerate(its) if i["all_five_trials_failed"]))


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; the stored solves of gt_run.py with the solver of sb_solve.py; data readings are not results", "smoke": SMOKE,
           "valve": SB.VALVE, "runs": {}}
    jpath, fpath = os.path.join(HERE, "sb_run%s.json" % TAG), os.path.join(HERE, "sb_fields%s.npz" % TAG)
    Rn, fields = out["runs"], {}
    if os.path.exists(jpath) and os.path.exists(fpath):                      # earlier calls: keep their runs
        Rn.update(json.load(open(jpath, encoding="utf-8"))["runs"])
        with np.load(fpath) as z:
            fields.update({n: z[n] for n in z.files})
    dump = lambda: json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)

    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    chains = (chz, chj)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    pw = G.pair_pass(G.load_map(os.path.join(GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"])
    w_plain = chz.w.clone()
    w_pass = w_plain * T64(pw)
    SP.install("wide")
    SB.install(S2)
    out["device"] = str(T64(np.zeros(1)).device)
    kb0 = bool(torch.equal(SB.readings216(), VW.readings()))
    log("KB0: readings216 equals vp_worlds.readings -> %s" % kb0)

    def solve(tag, wi, zvar, kss):
        blocks = [ND.BlockD("Z", chain=chz, var=zvar), ND.BlockD("J", chain=chj, var="_rule")]
        data = [blocks[0].data(wi, kss=kss), blocks[1].data(wi)]
        x, s = ND.run(blocks, data, tag, log, iters=ITERS)
        s["solver"] = SB.RECORDS.pop()
        assert not SB.RECORDS
        s["J"] = FF.reading(blocks[1], x, data[1])
        s["rows"] = [[int(B.nrow), int(B.G)] for B in blocks]
        del blocks, data
        torch.cuda.empty_cache()
        return x, s

    def two_passes(name, wi, zvar, kss, weight):
        chz.w = w_pass if weight else w_plain
        for ch in chains:
            ch.mode = M.MAIN
            ch.set_split(True)
            ch.point(None)
        xa, sa = solve(name + " pass 1", wi, zvar, kss)
        moved = [ch.point(xa) for ch in chains]
        del xa
        x, s = solve(name, wi, zvar, kss)
        s["pass_1"] = {"est": sa["est"], "chi2": sa["chi2"], "chi2_as_the_solver_left_it": sa["chi2_as_the_solver_left_it"], "solver": sa["solver"],
                       "pairs_whose_row_changed_before_pass_2": moved, "largest_move_in_posterior_errors": float(np.max(np.abs(E(s) - E(sa)) / SD(s)))}
        s["config"] = {"window": ND.WNAME[wi], "z_data": zvar or "as on 2026-12-04", "same_sign_factor": kss, "pass_weight": bool(weight)}
        Rn[name], fields[name.replace(".", "p")] = s, x.cpu().numpy()
        del x
        torch.cuda.empty_cache()
        e = s["solver"]["end_point"]
        log("   " + GR.line(name, s))
        log("   %s: pass 1 %s | pass 2 %s | full step at the end point %.2e of the scale, %.4f posterior errors -> %s   (%.0f s ; GPU peak %.2f GB)"
            % (name, brief(sa["solver"]), brief(s["solver"]), e["full_step_of_the_prior_scale"], e["full_step_in_posterior_errors"],
               "usable" if e["usable_as_a_reading"] else "NOT USABLE AS A READING", time.time() - t0,
               (torch.cuda.max_memory_allocated() / 2 ** 30) if torch.cuda.is_available() else 0.0))
        dump()
        np.savez(fpath, **fields)

    for name in GR.RUNS:
        wi, zvar, kss, weight = GR.PLAN[name]
        two_passes(name, wi, zvar, ND.KSS_Z if kss is None else kss, weight)

    # ------------------------------------------------------------------ known answers and predictions, judged as written
    ref = json.load(open(os.path.join(GT, "gt_run%s.json" % TAG), encoding="utf-8"))["runs"]
    T = out["tests"] = {"KB0": {"pass": kb0}}
    kb1, kb2 = {}, {}
    for name, s in Rn.items():
        early = []
        for lab, rec in (("pass 1", s["pass_1"]["solver"]), ("pass 2", s["solver"])):
            its = rec["iterations"]
            early += ["%s iteration %d" % (lab, j + 1) for j, i in enumerate(its[:-1]) if i["all_five_trials_failed"]]
        d = float(np.max(np.abs(E(s)[:48] - E(ref[name])[:48]) / SD(ref[name])[:48])) if name in ref else None
        same_cap = bool(name in ref and ref[name].get("iteration_cap") == s["iteration_cap"])
        judged = bool(not early and d is not None and same_cap)
        kb1[name] = {"five_failed_before_the_last_iteration": early, "largest_difference_to_the_stored_run_in_posterior_errors": d,
                     "stored_run_has_the_same_iteration_cap": same_cap, "judged": judged, "pass": (bool(d < 1e-6) if judged else None)}
        rel = 0.0
        for a, b in ((s["chi2"], s["chi2_as_the_solver_left_it"]), (s["pass_1"]["chi2"], s["pass_1"]["chi2_as_the_solver_left_it"])):
            for pa, pb in zip(a, b):
                for u, v in zip(pa, pb):
                    rel = max(rel, abs(u - v) / max(abs(u), 1e-300))
        kb2[name] = {"largest_relative_difference": rel, "pass": bool(rel < 1e-9)}
    T["KB1"] = {"runs": kb1, "pass": bool(all(v["pass"] for v in kb1.values() if v["judged"]) and any(v["judged"] for v in kb1.values()))}
    T["KB2"] = {"runs": kb2, "pass": bool(all(v["pass"] for v in kb2.values()))}
    hpath = os.path.join(GT, "gt_run_history%s.json" % TAG)
    if "main_n2.0" in Rn and os.path.exists(hpath):
        hist = json.load(open(hpath, encoding="utf-8"))["passes"]
        mine = [Rn["main_n2.0"]["pass_1"]["solver"], Rn["main_n2.0"]["solver"]]
        same_n = [len(m["iterations"]) == len(h["iterations"]) for m, h in zip(mine, hist)]
        same_lam, worst = True, 0.0
        for m, h in zip(mine, hist):
            for im, ih in zip(m["iterations"], h["iterations"]):
                same_lam &= bool(float("%.3g" % im["lam"]) == ih["lam"])
                tm, th = [t[1] for t in im["trials"]], ih["F_trials"]
                same_lam &= bool(len(tm) == len(th))
                worst = max([worst] + [abs(a - b) for a, b in zip(tm, th)])
        T["KB3"] = {"iterations": [len(m["iterations"]) for m in mine], "iterations_in_the_history": [len(h["iterations"]) for h in hist],
                    "same_step_factors_and_trial_counts": bool(same_lam), "largest_difference_of_a_trial_objective": worst,
                    "pass": bool(all(same_n) and same_lam and worst < 1e-7)}
    if "main_n2.0" in Rn:
        e = Rn["main_n2.0"]["solver"]["end_point"]
        a, b = e["full_step_of_the_prior_scale"], e["full_step_in_posterior_errors_functionals"]["largest"]
        r = KB4_REF[bool(SMOKE)]
        T["KB4"] = {"full_step_of_the_prior_scale": a, "full_step_in_posterior_errors_of_the_functionals": b, "reference": list(r),
                    "by_field": e["full_step_of_the_prior_scale_by_field"], "pass": bool(two_figures(a, r[0]) and two_figures(b, r[1]))}
    if not SMOKE and all(n in Rn for n in GR.PLAN):
        P_ = out["predictions"] = {}
        ends = {n: Rn[n]["solver"]["end_point"]["full_step_in_posterior_errors"] for n in GR.PLAN}
        P_["PB1"] = {"runs_with_the_branch_before_the_last_iteration": [n for n in GR.PLAN if kb1[n]["five_failed_before_the_last_iteration"]],
                     "hit": bool(all(not kb1[n]["five_failed_before_the_last_iteration"] for n in GR.PLAN))}
        P_["PB2"] = {"full_step_at_the_end_point_in_posterior_errors": ends, "hit": bool(all(v <= SB.VALVE for v in ends.values()))}
        P_["PB3"] = {"floor_runs": {n: ends[n] for n in FLOOR_RUNS}, "others": {n: ends[n] for n in GR.PLAN if n not in FLOOR_RUNS},
                     "hit": bool(all(0.005 <= ends[n] <= 0.05 for n in FLOOR_RUNS) and all(ends[n] < 0.005 for n in GR.PLAN if n not in FLOOR_RUNS))}
        last = {n: Rn[n]["solver"]["iterations"][-1] for n in FLOOR_RUNS}
        P_["PB4"] = {n: {"all_five_trials_failed": i["all_five_trials_failed"], "objective_after_minus_before": i["objective_after"] - i["objective_before"],
                         "objective_the_old_solver_carried_minus_before": i["trials"][-1][1] - i["objective_before"]} for n, i in last.items()}
        P_["PB4"]["hit"] = bool(all(i["all_five_trials_failed"] and 0.0 < i["objective_after"] - i["objective_before"] < 5e-3 for i in last.values()))
        log("predictions: " + json.dumps(P_))
    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps({k: (v if k in ("KB0", "KB3", "KB4") else {"pass": v["pass"]}) for k, v in T.items()}))
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

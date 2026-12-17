# -*- coding: utf-8 -*-
"""FGDATA1-REV1, step S9c (CPU): S9_verdict.json from S2_solve.json (alarm, active solution, draws, top charge rows),
S9_g4.json (the 32 tests on the active solution), S9_ka8.json and S9_ka9.json.  Nothing is recomputed here.
usage: python -B s9_verdict.py [smoke]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")
T = "_smoke" if (len(sys.argv) > 1 and sys.argv[1] == "smoke") else ""
load = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))


def kn_counts(prefix):
    """KN0 / KN1 of interp/gi_model.py in the template logs of this run (templates/logs/gi_<prefix>_*_real.log)."""
    import glob
    c = {"KN0": [0, 0], "KN1": [0, 0]}
    for f in sorted(glob.glob(os.path.join(HERE, "templates", "logs", "gi_%s_*_real.log" % prefix))):
        last = open(f, encoding="utf-8").read().strip().splitlines()[-1]
        ka = json.loads(last[last.index("{"):])["known_answers"]
        for k in c:
            c[k][1] += 1
            c[k][0] += int(bool(ka[k].get("pass", False)))
    return {k: "%d of %d" % tuple(v) for k, v in c.items()}, all(v[0] == v[1] and v[1] > 0 for v in c.values())


def validity(K):
    """The G4 part is valid when KA8 passes and gi_model's KN0 / KN1 pass in every template run (KA8 runs and draw runs)."""
    ka8 = K.get("KA8", {})
    c8, ok8 = kn_counts("ka8")
    cr, okr = kn_counts("rev")
    ok = bool(ka8.get("pass") and ok8 and okr)
    return {"valid_as_the_formal_G4": ok, "device_of_the_templates": "GPU (rebuild of 2026-12-14, approved by Ziqing)",
            "KA8": ka8, "gi_model_KN_in_KA8_runs": c8, "gi_model_KN_in_draw_runs": cr,
            "earlier_CPU_version": "S9_verdict_cpu.json (templates on the CPU; KA8 and KN1 failed; not valid; kept as a record)",
            "alarm_part_unaffected": "S2 does not use these templates; KA3-KA7 pass"}


def short(t):
    return {"resonance": t["configuration"].split("|")[0], "cells": t["cells"], "label": t["label"], "quantity": t["quantity"],
            "value": t["value"], "expectation": t["expectation"], "stat": t["stat"], "posterior": t["posterior"],
            "rows_in_quadrature_decided": (t["total_decided"] ** 2 - t["stat"] ** 2 - t["posterior"] ** 2) ** 0.5 if t["total_decided"] ** 2 > t["stat"] ** 2 + t["posterior"] ** 2 else 0.0,
            "total": t["total_decided"], "pull": t["pull_decided"], "pull_stat_only": t["pull_stat_only"], "pull_B": t["pull_B"], "pull_ALL": t["pull_ALL"],
            "rows": t["rows"], "at_bound_central": t["at_bound_central"], "at_bound_in_draws": t["at_bound_in_draws"],
            "posterior_mean_shift_listed_not_used": t["posterior_mean_shift_listed_not_used"]}


def main():
    s2, g4 = load("S2_solve%s.json" % T), load("S9_g4%s.json" % T)
    v = s2["verdict"]
    K = dict(s2["known_answers"])
    for n, k in (("S9_ka8.json", "KA8"), ("S9_ka9.json", "KA9")):
        if os.path.exists(os.path.join(HERE, n)):
            K[k] = load(n)[k]
    tests = [short(t) for t in g4["tests"]]
    big = max(tests, key=lambda t: abs(t["pull"]))
    out = {"label": "FGDATA1-REV1 S9: verdict (8.8 alarm on the data, 8.7 G4 on the active solution); clean-room second implementation",
           "smoke": bool(T),
           "alarm": {"X_data": v["X_data"], "line": v["line"], "alarm": v["alarm"], "verdict": v["verdict"], "active_solution": v["active_solution"],
                     "controls_X": v["controls_X"], "common_d": v["common_d"], "O_phi_average_per_eta_bin": v["O_phi_average_per_eta_bin"],
                     "controls_d": v.get("controls_d"), "top10_charge_rows": v["top10_charge_rows"]},
           "solver": {"end_point_of_the_active_solution_in_posterior_errors": v["end_point_of_the_active_solution"], "valve": 0.05,
                      "end_points": {n: s2["solutions"][n]["end_point"]["full_step_in_posterior_errors"] for n in s2["solutions"]},
                      "iterations": v["iterations"], "cap_hits": v["cap_hits"],
                      "cap_hits_total": int(sum(sum(map(int, c)) for c in v["cap_hits"].values()))},
           "active_readings": v["active_readings"],
           "posterior_draws": s2["draws"],
           "g4": {"line": g4["line"], "tests_judged": len(tests), "g4_passed": g4["g4_passed"], "largest_abs_pull": abs(big["pull"]),
                  "largest": [big["resonance"], big["label"], big["quantity"], big["pull"]],
                  "above_the_line": g4["summary"]["decided"]["above_the_line"], "summary_by_assembly": g4["summary"],
                  "combined": g4["combined"], "tests": tests, "reported_beside": [short(t) for t in g4["beside"]]},
           "validity_of_the_G4_part": validity(K),
           "known_answers": {k: (K[k] if k != "KA4" else K[k]) for k in sorted(K)},
           "known_answers_pass": {k: (K[k]["pass"] if "pass" in K[k] else all(x["pass"] for x in K[k].values())) for k in sorted(K)}}
    json.dump(out, open(os.path.join(HERE, "S9_verdict%s.json" % T), "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps({"alarm": out["alarm"]["alarm"], "X": out["alarm"]["X_data"], "active": out["alarm"]["active_solution"],
                      "g4_passed": out["g4"]["g4_passed"], "largest_abs_pull": out["g4"]["largest"], "KA": out["known_answers_pass"]}, default=float))


if __name__ == "__main__":
    main()

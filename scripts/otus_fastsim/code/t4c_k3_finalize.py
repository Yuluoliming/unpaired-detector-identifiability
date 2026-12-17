"""T4c K3 finalisation: apply the documented selection rule to the pilot runs.

Rule (task book K3): among the bias settings tested, choose the one that maximises
    min over the 16 anchor cells of N_eff, divided by CPU-seconds,
ties going to the weaker bias (smaller max weight).

Documented deviations (recorded in the JSON, both options always reported):
  D1  the 16-cell minimum is 0 for every candidate, because the pbarT 40-200 GeV row
      is unreachable at pilot statistics -> maximise the 12-training-cell minimum
      (ieta 0-3 x ipt 1-3, pbarT 5-40 GeV) per CPU-second instead.
  D2  the candidate that wins the literal 16-cell metric wins only through cells that
      hold fewer than 20 unweighted events at pilot statistics (a handful of events,
      Poisson noise) -> that minimum is not a population estimate, so fall back to
      the 12-training-cell metric as in D1.  Both the literal winner and the chosen
      one, with the unweighted counts of the cells attaining the minimum, are kept.

Runs still going when the pilot was stopped use the elapsed wall clock at the stop
(~2,960 s).  The selection metric N_eff / CPU-second is intensive, so it does not
depend on how many events a run got through; each run records its own status.
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4c_k3_analyze import analyse, PILOT_DIR, MU_PT_MIN, MU_ETA_MAX, ETA_EDGES, PT_EDGES

STOP_WALL_S = 2960.0
MIN_CELL_EVENTS = 20
STATE_NAME = {443: "jpsi", 100443: "psi2s", 553: "ups1s"}


def min_attaining_cells(r):
    """16-cell entries (ieta*5+ipt, ipt>=1) whose N_eff attains the minimum."""
    vals = [(r["neff_per_cell"][i], i) for i in range(20) if (i % 5) >= 1]
    mn = min(v for v, _ in vals)
    tol = mn * 1.001 + 1e-12
    return [i for v, i in vals if v <= tol]


def main():
    tim = {}
    for line in open(os.path.join(PILOT_DIR, "timings.txt")):
        p = line.split()
        if len(p) == 3:
            tim[(int(p[0]), p[1])] = float(p[2])
    out = {
        "task": "T4c K3",
        "rule": "maximise min_over_16_cells(N_eff) / CPU-second; ties go to the weaker bias "
                "(smaller max weight)",
        "rule_deviations": {
            "D1": "if the 16-cell minimum is 0 for every candidate (the pbarT 40-200 GeV row "
                  "is unreachable at pilot statistics), maximise the 12-training-cell minimum "
                  "(ieta 0-3 x ipt 1-3, pbarT 5-40 GeV) per CPU-second instead",
            "D2": "if the literal winner attains its 16-cell minimum only through cells holding "
                  "fewer than %d unweighted pilot events, that minimum is Poisson noise and is "
                  "not used; the 12-training-cell metric decides, as in D1" % MIN_CELL_EVENTS,
        },
        "pilot_dir": PILOT_DIR, "n_events_per_run": 20000, "qed": 0,
        "stopped_at_wall_s_for_unfinished_runs": STOP_WALL_S,
        "note_terminated": "the pilot processes were stopped once the ranking was stable; each "
                           "run records its status and the wall time used for the metric",
        "acceptance": {"mu_pt_min": MU_PT_MIN, "mu_abs_eta_max": MU_ETA_MAX,
                       "eta_edges": ETA_EDGES, "pt_edges": PT_EDGES,
                       "cells_16": "ieta 0-3 x ipt 1-4 (pbarT 5-200 GeV)",
                       "cells_12": "ieta 0-3 x ipt 1-3 (pbarT 5-40 GeV)",
                       "note": "abseta=0.5(|eta1|+|eta2|), apt=0.5(pt1+pt2), searchsorted "
                               "side=right then clip (dimuon_anchor/code/measure_anchor.py:220-225)"},
        "resonances": {},
    }
    for st in (443, 100443, 553):
        runs = {}
        for fn in sorted(os.listdir(PILOT_DIR)):
            mm = re.fullmatch(r"gen_(\d+)_(.+)\.csv", fn)
            if not mm or int(mm.group(1)) != st:
                continue
            tag = mm.group(2)
            if (st, tag) in tim:
                wall, status = tim[(st, tag)], "completed"
            else:
                wall, status = STOP_WALL_S, "terminated_at_stop"
            r = analyse(st, os.path.join(PILOT_DIR, fn), wall)
            mm2 = re.fullmatch(r"pow(\d+)_ref(\d+)", tag)
            r["bias_pow"], r["bias_ref"] = (int(mm2.group(1)), int(mm2.group(2))) if mm2 else (0, 0)
            r["status"] = status
            r["csv"] = os.path.join(PILOT_DIR, fn)
            cells = min_attaining_cells(r)
            r["min16_attaining_cells"] = [
                {"ieta": i // 5, "ipt": i % 5, "n_events": r["n_per_cell"][i],
                 "neff": r["neff_per_cell"][i]} for i in cells]
            runs[tag] = r
        cand = [t for t in runs if runs[t]["bias_pow"] > 0]
        literal = max(cand, key=lambda t: (runs[t]["min16_per_cpu_s"], -runs[t]["weight_max"]))
        lit_neff = runs[literal]["min16_per_cpu_s"]
        lit_n = min(c["n_events"] for c in runs[literal]["min16_attaining_cells"])
        if lit_neff > 0 and lit_n >= MIN_CELL_EVENTS:
            chosen, metric, dev = literal, "min16_per_cpu_s", False
        else:
            chosen = max(cand, key=lambda t: (runs[t]["min12_per_cpu_s"], -runs[t]["weight_max"]))
            metric, dev = "min12_per_cpu_s", True
        out["resonances"][str(st)] = {
            "state": STATE_NAME[st], "runs": runs,
            "literal_choice_by_rule": literal,
            "literal_min16_per_cpu_s": lit_neff,
            "literal_min16_min_unweighted_events": lit_n,
            "chosen": chosen, "chosen_metric": metric, "deviation_applied": dev,
            "chosen_pow": runs[chosen]["bias_pow"], "chosen_ref": runs[chosen]["bias_ref"],
        }
    os.makedirs("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c", exist_ok=True)
    with open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json", "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("%-6s %-13s %-18s %5s %7s %7s %7s %9s %9s" % (
        "state", "tag", "status", "wall", "Nstor", "Nwin", "min16", "min16/s", "min12/s"))
    for st, blk in out["resonances"].items():
        for tag, r in blk["runs"].items():
            print("%-6s %-13s %-18s %5.0f %7d %7d %7.1f %9.2e %9.2e" % (
                st, tag, r["status"], r["wall_s"], r["n_stored"], r["n_anchor_window"],
                r["neff_min_16"], r["min16_per_cpu_s"], r["min12_per_cpu_s"]))
        print("   literal %s (min16=%.1f from cells with %d..%d events) -> CHOSEN %s by %s%s" % (
            blk["literal_choice_by_rule"], blk["literal_min16_per_cpu_s"],
            blk["literal_min16_min_unweighted_events"],
            max(c["n_events"] for c in blk["runs"][blk["literal_choice_by_rule"]]["min16_attaining_cells"]),
            blk["chosen"], blk["chosen_metric"], "  [deviation]" if blk["deviation_applied"] else ""))
    print(json.dumps({s: {"chosen": b["chosen"], "pow": b["chosen_pow"], "ref": b["chosen_ref"]}
                      for s, b in out["resonances"].items()}, indent=1))


if __name__ == "__main__":
    main()

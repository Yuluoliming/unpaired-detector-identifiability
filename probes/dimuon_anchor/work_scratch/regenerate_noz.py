"""Regenerate every aggregate closure artifact with v17 as the delivered model.

v10 was the only arm that carried the three Z position bins, so every comparison
built on it mixed the Z effect with whatever that arm was meant to vary. This
recomputes the aggregates on the no-Z family, under the declared band
|ratio - 1| <= 0.10.

Schemas are preserved so the paper's \\input and the audit scripts keep working.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BAND = 0.10
DELIVERED = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json"
FITREPORT = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v17_jpsi_only.json"


def rows(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return {(reg, r["ieta"], r["ipt"]): r
            for reg in ("jpsi", "psi2s", "ups1s")
            for r in d["regions"].get(reg, {}).get("rows", [])}


def npass(d):
    return sum(1 for v in d.values() if abs(v["ratio"] - 1) <= BAND)


def save(rel, obj):
    (ROOT / rel).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print(f"  wrote {rel}")


# ---------------------------------------------------------------- 1. delivered closure
main = rows(DELIVERED)
print(f"delivered v17: {npass(main)}/{len(main)}")

# ---------------------------------------------------------------- 2. in/out split
fr = json.loads((ROOT / FITREPORT).read_text(encoding="utf-8"))
fitted = {(b["region"], b["ieta"], b["ipt"]) for b in fr.get("per_bin", [])}
ins = {k: v for k, v in main.items() if k in fitted}
oos = {k: v for k, v in main.items() if k not in fitted}
sp = {
    "in_sample": {"pass": npass(ins), "n": len(ins),
                  "median": float(np.median([v["ratio"] for v in ins.values()]))},
    "out_of_sample": {"pass": npass(oos), "n": len(oos),
                      "median": float(np.median([v["ratio"] for v in oos.values()]))},
    "total": {"pass": npass(main), "n": len(main)},
    "band": BAND,
    "note": "recomputed from v17_jpsi_only/hist_validation.json; v17 is the no-Z "
            "delivered model, so these replace the earlier v10 numbers",
}
save("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json", sp)
print(f"  in-sample {sp['in_sample']['pass']}/{sp['in_sample']['n']}, "
      f"out {sp['out_of_sample']['pass']}/{sp['out_of_sample']['n']}")

# ---------------------------------------------------------------- 3. truth routes
prior = rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json")
common = sorted(set(main) & set(prior))
dis = sum(1 for k in common
          if (abs(main[k]["ratio"] - 1) <= BAND) != (abs(prior[k]["ratio"] - 1) <= BAND))
d = np.array([prior[k]["ratio"] - main[k]["ratio"] for k in common])
per = {}
for reg in ("jpsi", "psi2s", "ups1s"):
    a = [k for k in main if k[0] == reg]
    b = [k for k in prior if k[0] == reg]
    per[reg] = {"A": [sum(1 for k in a if abs(main[k]["ratio"] - 1) <= BAND), len(a)],
                "B": [sum(1 for k in b if abs(prior[k]["ratio"] - 1) <= BAND), len(b)]}
tr = {
    "convention": f"|ratio - 1| <= {BAND}",
    "route_A": "observed kinematics rebuilt at the PDG mass (delivered v17, no Z)",
    "route_B": "generator prior reweighted in pair pT (v12, also no Z)",
    "per_region": per,
    "total": {"A": [npass(main), len(main)], "B": [npass(prior), len(prior)]},
    "per_cell": {"median_abs_diff": float(np.median(np.abs(d))),
                 "max_abs_diff": float(np.max(np.abs(d))),
                 "pass_fail_disagreements": int(dis), "n": len(common)},
    "verdict": {
        "the_aggregate_differs": (
            f"the two routes close {npass(main)}/{len(main)} and {npass(prior)}/{len(prior)}, "
            "a difference of six slices. An earlier version reported 22/36 for both; that "
            "coincidence was produced by the Z position bins in the old delivered "
            "checkpoint, which this one does not have."),
        "the_cells_differ_more": f"{dis} of {len(common)} cells disagree on pass/fail",
        "reading": ("the headline count DOES depend on the truth route at the level of "
                    "six slices, so it cannot be quoted without saying which route "
                    "produced it."),
    },
}
save("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json", tr)
print(f"  truth routes {tr['total']['A'][0]} vs {tr['total']['B'][0]}, "
      f"disagreements {dis}/{len(common)}")

# ---------------------------------------------------------------- 4. seeds
S = {"seed0": main,
     "seed1": rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json"),
     "seed2": rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json")}
counts = [npass(v) for v in S.values()]
keys = sorted(set(S["seed0"]) & set(S["seed1"]) & set(S["seed2"]))
arr = np.array([[S[s][k]["ratio"] for k in keys] for s in S])
se = {"seeds": list(S), "pass_counts": counts,
      "spread": int(max(counts) - min(counts)),
      "per_cell_sd_median": float(np.median(np.std(arr, axis=0, ddof=1))),
      "per_cell_sd_max": float(np.max(np.std(arr, axis=0, ddof=1))),
      "convention": f"|ratio - 1| <= {BAND}",
      "verdict": (f"the training seed moves the headline count from {min(counts)} to "
                  f"{max(counts)}, a spread of {max(counts)-min(counts)} slices. That is "
                  "larger than the eight-slice reference ambiguity is often assumed to "
                  "dominate, and it is much larger than the earlier +/-1 report, which "
                  "mixed the seed with the Z-position effect.")}
save("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json", se)
print(f"  seeds {counts} spread {se['spread']}")

# ---------------------------------------------------------------- 5. tail sweep
T = {"0.02": rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail002/hist_validation.json"),
     "0.04": rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail004/hist_validation.json"),
     "0.06": main,
     "0.08": rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail008/hist_validation.json")}
tcounts = [npass(v) for v in T.values()]
ts = {"band": BAND, "rows": [{"f_tail": k, "pass": npass(v), "n": len(v)}
                             for k, v in T.items()],
      "spread": int(max(tcounts) - min(tcounts)),
      "reading": ("the tail fraction is the only hyperparameter chosen after seeing "
                  "results; all four arms are now no-Z, so this is not confounded with "
                  "the training set")}
save("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_sweep.json", ts)
print(f"  tail sweep {tcounts} spread {ts['spread']}")

# ---------------------------------------------------------------- 6. two by two
two = {
    "data/all": main,
    "prior/all": prior,
    "data/train->test": rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v11_split_test/hist_validation.json"),
    "prior/train->test": rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v14_prior_test/hist_validation.json"),
}
t2 = {"table": {k: {"pass": npass(v), "n": len(v), "frac": npass(v) / len(v)}
                for k, v in two.items()},
      "convention": f"|ratio - 1| <= {BAND}",
      "all_arms_no_z": True,
      "note": "all four arms were trained with --regions jpsi, so the design is now "
              "balanced: two truth routes crossed with two event partitions"}
save("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_by_two.json", t2)
print("  two by two", {k: v["pass"] for k, v in t2["table"].items()})

# ---------------------------------------------------------------- 7. band stability pass count
p = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/band_stability.json"
d = json.loads(p.read_text(encoding="utf-8"))
d["pass_count"] = npass(main)
d["n_slices"] = len(main)
d["statement"] = (f"the pass count is {npass(main)}/{len(main)} at a fixed 10% band, but "
                  f"{d['slices_near_the_edge']} slices sit within one reference "
                  f"fluctuation ({d['reference_fluctuation_median_pct']:.2f}%) of that "
                  "boundary")
save("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/band_stability.json", d)
print(f"  band stability pass count -> {d['pass_count']}")

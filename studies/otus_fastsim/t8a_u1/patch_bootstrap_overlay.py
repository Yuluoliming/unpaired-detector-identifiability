import json, os, sys
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
p = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U1_k5_recheck.json")
d = json.load(open(p, encoding="utf-8"))
_pb = open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_u1", "probe_boot_vs_err_result.json"), "rb").read()
probe = json.loads(_pb.decode("utf-16") if _pb[:2] in (b"\xff\xfe", b"\xfe\xff") else _pb.decode("utf-8-sig"))
aux = {}
for cell, v in probe.items():
    aux[cell] = {}
    for q in ("mu", "sigma"):
        e, b = v[q]["k5_err"], v[q]["boot_std"]
        aux[cell][q] = {"k5_err": e, "bootstrap_std": b, "ratio_bootstrap_over_k5": b / e, "n_boot": v[q]["n"]}
ratios = [aux[c][q]["ratio_bootstrap_over_k5"] for c in aux for q in aux[c]]
cand = []
for state, pk in d.get("inputs", {}).get("priors", {}).items() if False else []:
    pass
# candidate pool: ups1s cells that need bootstrap (n_eff>=200) and use the low-stat fit path (sum_w<500)
for state in ("jpsi", "psi2s", "ups1s"):
    piv = d.get("inputs", {}).get("priors", {}).get(state, {})
for entry in d.get("entries", []):
    if entry.get("state") != "ups1s":
        continue
    nb = entry.get("n_eff_biased")
    sb = entry.get("sum_w_biased")
    if nb is not None and sb is not None and nb >= 200.0 and sb < 500.0:
        lab = "%s/%s/%s" % (entry["state"], entry["side"], entry["cell"])
        if lab not in cand:
            cand.append(lab)
d["bootstrap_overlay"] = {
    "status": "not_completed_aborted_at_wallclock_cap",
    "attempted_run": {
        "command": "py -3.10 -u code/t8a_u1_k5_recheck.py --reps 200 --workers 6 --out work/u1_tmp/full_test.json",
        "started_local": "2026-11-07T15:03:03-08:00",
        "aborted_local": "2026-11-07T16:06:41-08:00",
        "wall_seconds_at_abort": 3798,
        "n_cells_requested": 79,
        "n_cells_completed": 76,
        "n_cells_pending": 3,
        "n_reps": 200,
        "seed": 20261107,
        "workers": 6,
    },
    "reason": "The last 3 bootstrap cells are Upsilon(1S) low-stat cells (sum_w in the fit window 200-500 GeV, n_eff >= 200, so each replicate runs a 5-6 parameter low-stat fit); each such cell needs tens of minutes of CPU and exceeded the agreed wall-clock cap. No rule, fit window, n_eff gate, sigma gate or estimator was changed to force completion, and no per-cell partial result was merged or extrapolated.",
    "consequence": "In this file the variants change_2_only_bootstrap and change_1_and_2_bootstrap remain null and bootstrap_meta.n_reps is 0 (this file was produced by the --reps 0 run); interpretation (2) is fully covered by the N_eff variants (neff and neff_rows), which are complete for all 196 tests. No other field depends on the bootstrap run.",
    "no_rule_change": True,
    "pending_cell_pool": {"description": "ups1s cells that require bootstrap (n_eff_biased>=200) and use the low-stat fit path (sum_w_biased<500); the 3 pending cells are a subset (exact identity not serialised because the run was aborted)", "cells": sorted(cand)},
    "auxiliary_probe": {
        "file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u1/probe_boot_vs_err_result.json",
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u1/probe_boot_vs_err.py",
        "description": "200 event-level weighted-bootstrap replicates (Poisson(1) multipliers, identical per-cell seed scheme as the main script: SeedSequence([20261107, state_idx, side_idx, 100*ieta+ipt])) for 3 cells x 2 models x 2 quantities, comparing the K5 fit error with the bootstrap standard deviation. Not part of the 79-cell grid; auxiliary evidence only.",
        "cells": aux,
        "ratio_min": min(ratios),
        "ratio_median": sorted(ratios)[len(ratios)//2],
        "ratio_max": max(ratios),
        "reading": "The K5 quoted fit errors underestimate the actual weighted-sample scatter by about a factor 2-3 in these cells, i.e. explanation (2) is supported qualitatively; it is not used to change any reported pull."
    }
}
notes = d.setdefault("notes", [])
msg = "bootstrap 200-rep overlay aborted at the agreed wall-clock cap: 76/79 cells completed, 3 ups1s low-stat cells pending; the two bootstrap variants stay null in this file; no rule/window/gate/estimator change and no merging; see bootstrap_overlay."
if msg not in notes:
    notes.append(msg)
tmp = p + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(d, f, indent=1, ensure_ascii=False)
os.replace(tmp, p)
print("patched", os.path.getsize(p), "bytes")
print("candidate_pool:", len(cand))
print("ratios:", round(min(ratios),3), round(sorted(ratios)[len(ratios)//2],3), round(max(ratios),3))


import json, os
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p))
print("generated", d["generated_at_utc"], "pending", d["pending"], "blocked", d["blocked"])
print("size", os.path.getsize(p))
u=d["resonances"]["ups1s"]
print("mis keys", list(u["mixed_scope_reference"].keys()))
print("n_usable", u["mixed_scope_reference"]["n_usable_slices"])
for e in u["mixed_scope_reference"]["by_cell"]:
    if e["usable_ups1s_anchor"]:
        print(e["label"], "den_frac mu/sig", e["denominator_mu_err_frac"], e["denominator_sigma_err_frac"],
              "rMuA/B", e["ratio_mu"]["modelA"], e["ratio_mu"]["modelB"],
              "rSigA/B", e["ratio_sigma"]["modelA"], e["ratio_sigma"]["modelB"])
print("caveats count", len(d["caveats"]))
for c in d["caveats"]:
    if "Upsilon(1S)" in c: print("CAV:", c)
print("inputs")
for i in d["provenance"]["inputs"]: print(i["path"], i.get("rows"), i["sha256"][:16], i["used_by"])
print("composition", u.get("noFSR_composition"))
print("timestamps", d["timestamps"])
print("timing", d["timing_s"])

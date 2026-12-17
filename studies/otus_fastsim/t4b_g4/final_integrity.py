
import json, os, hashlib
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p))
print("JSON bytes", os.path.getsize(p), "generated", d["generated_at_utc"], "pending", d["pending"], "blocked", d["blocked"])
print("keys", sorted(d.keys()))
print("resonances", sorted(d["resonances"].keys()))
for st in ("jpsi","psi2s","ups1s"):
    r=d["resonances"][st]
    print(st, "pairs", r["n_pairs_noFSR"], r["n_pairs_FSR"], "acc", r["acceptance"]["n_acc_noFSR"], r["acceptance"]["n_acc_FSR"],
          "status", r["summary"]["per_cell_literal_status_counts"], "n_ok", sum(1 for c in r["cells"] if c["status"]=="ok"))
    for tier in ("all","eta_acc","anchor_acc"):
        rec=r["pooled"][tier]
        print(" ",tier, "A dmu", rec["dmu_over_mu"]["modelA"], "A dsig", rec["dsigma_over_sigma"]["modelA"], "B dmu", rec["dmu_over_mu"]["modelB"], "B dsig", rec["dsigma_over_sigma"]["modelB"])
    ms=r.get("mixed_scope_reference")
    if ms:
        xs=[(e["ratio_mu"][m],e["label"],m) for e in ms["by_cell"] for m in ("modelA","modelB") if e["ratio_mu"].get(m)]
        ys=[(e["ratio_sigma"][m],e["label"],m) for e in ms["by_cell"] for m in ("modelA","modelB") if e["ratio_sigma"].get(m)]
        print("  mixed max mu", max(xs), "max sig", max(ys))
print("OTUS vars", {k:(v["n_pairs"], sorted(v["pooled"].keys())) for k,v in d["otus_reference"]["variants"].items()})
for f in ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/figs/G4_jpsi.png","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/figs/G4_psi2s.png","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/figs/G4_ups1s.png","C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4b_STATUS_G4.md","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_g4_run.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_g4_common.py"):
    fp=f; print(f, os.path.getsize(fp), hashlib.sha256(open(fp,"rb").read()).hexdigest()[:16])
print("caveats", len(d["caveats"]))
print("status has OTUS", "OTUS-1S reference" in open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4b_STATUS_G4.md",encoding="utf-8").read())
print("status bytes", os.path.getsize("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4b_STATUS_G4.md"))

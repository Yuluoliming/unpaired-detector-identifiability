import json, os
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p, encoding="utf-8"))
print("size", os.path.getsize(p))
print("generated", d["generated_at_utc"], "pending", d.get("pending"), "blocked", d.get("blocked"))
print("sign", json.dumps(d.get("sign_convention"), ensure_ascii=False))
for st in ("jpsi","psi2s"):
    print(st, "interp:")
    print(" ", d["resonances"][st]["pooled"]["anchor_acc"].get("interpretation"))
    print(st, "composition", d["resonances"][st].get("noFSR_composition"), "zprior_only", d["resonances"][st].get("noFSR_zprior_only"))
print("caveats", len(d["caveats"]))

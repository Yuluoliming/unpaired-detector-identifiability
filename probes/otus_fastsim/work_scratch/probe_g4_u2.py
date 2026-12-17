import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
u = d["resonances"]["ups1s"]
for k in ("per_cell_genbin", "per_cell_genbin_no_acceptance", "mixed_scope_reference", "noFSR_composition", "flags"):
    print("==", k, type(u.get(k)))
print(json.dumps(u.get("mixed_scope_reference"), ensure_ascii=False)[:1500])
print("summary keys", list(u["summary"]))
print(json.dumps(u["summary"].get("per_cell_literal_status_counts"), ensure_ascii=False))

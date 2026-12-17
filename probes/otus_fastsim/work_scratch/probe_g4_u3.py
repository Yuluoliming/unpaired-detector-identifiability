import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
m = d["resonances"]["ups1s"]["mixed_scope_reference"]
best = {"ratio_mu": {"modelA": (0, None), "modelB": (0, None)}, "ratio_sigma": {"modelA": (0, None), "modelB": (0, None)}}
for c in m["by_cell"]:
    for q in ("ratio_mu", "ratio_sigma"):
        for M in ("modelA", "modelB"):
            v = c[q].get(M)
            if v is not None and v > best[q][M][0]:
                best[q][M] = (v, c["label"])
print(json.dumps(best, ensure_ascii=False))
print("by_cell n", len(m["by_cell"]), "usable", sum(1 for c in m["by_cell"] if c["usable_ups1s_anchor"]))
print(json.dumps(d["resonances"]["ups1s"]["noFSR_composition"], ensure_ascii=False)[:600])

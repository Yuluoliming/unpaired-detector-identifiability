import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
m = d["resonances"]["jpsi"]["anchor"]["mixed_scope_reference"]
print("cell keys", list(m["by_cell"][0]))
def lab(c):
    return c.get("label") or f"e{c['ieta']}p{c['ipt']}"
for q in ("ratio_mu", "ratio_mu_err", "ratio_sigma", "ratio_sigma_err"):
    best = (0, None, None)
    for c in m["by_cell"]:
        for M in ("modelA", "modelB"):
            v = c[q].get(M)
            if v is not None and v > best[0]:
                best = (round(v, 3), lab(c), M)
    print(q, "max", best)

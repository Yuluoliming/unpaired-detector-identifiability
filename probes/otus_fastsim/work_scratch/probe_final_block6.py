import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
for s in ("jpsi",):
    m = d["resonances"][s]["anchor"]["mixed_scope_reference"]
    print("note:", m.get("note"))
    print("keys:", list(m))
    print("inclusive:", json.dumps({k: v for k, v in m.items() if "inclusive" in k or k.startswith("ratio")}, ensure_ascii=False)[:900])
    for q in ("ratio_mu", "ratio_mu_err", "ratio_sigma", "ratio_sigma_err"):
        best = (0, None, None)
        for i, c in enumerate(m["by_cell"]):
            for M in ("modelA", "modelB"):
                v = c[q].get(M)
                if v is not None and v > best[0]:
                    best = (v, c["label"], M)
        print(q, "max", best)

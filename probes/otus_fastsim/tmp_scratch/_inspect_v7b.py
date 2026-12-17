import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json", encoding="utf-8"))
for reg, r in d["regions"].items():
    print("==", reg, list(r.keys()))
    print("  nominal:", {k: r["cases"]["nominal"][k] for k in ("rel_mu_pct","rel_sigma_pct")})
    print("  extra keys:", [k for k in r if k not in ("cases","d20_items_1_3","caveats")])

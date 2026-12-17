import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json", encoding="utf-8"))
for reg in ("ups1s","z"):
    r = d["regions"][reg]
    print("==", reg, "n_used", r.get("n_used"), "summary", json.dumps(r.get("summary"), ensure_ascii=False)[:400])
    cells = r["cells"]
    k0 = list(cells)[:3]
    for k in k0:
        print("  cell", k, json.dumps(cells[k], ensure_ascii=False)[:500])
    print("  fsr_sigma_effect_pct", json.dumps(r.get("fsr_sigma_effect_pct"), ensure_ascii=False)[:400])

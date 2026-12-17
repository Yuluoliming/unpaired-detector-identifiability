import json
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_4_cz_nofsr.json", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_4_cz_nominal.json"]:
    d = json.load(open(f, encoding="utf-8"))
    print("==", f, list(d.keys()))
    print(json.dumps(d, ensure_ascii=False)[:900])
    print()

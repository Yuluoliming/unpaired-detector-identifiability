import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G1_settings_test.json", encoding="utf-8"))
print(list(d))
for k, v in d.items():
    if k.startswith("comparison") or "test" in k:
        print(k, json.dumps(v, ensure_ascii=False)[:1200])

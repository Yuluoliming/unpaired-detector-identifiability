import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power/_reportcheck/results.json", encoding="utf-8"))
r = d["readouts"]
for k in list(r.keys()):
    print("="*20, k)
    print(str(r[k])[:1600])
    print()

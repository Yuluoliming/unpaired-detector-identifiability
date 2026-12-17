import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_calibration/results.json", encoding="utf-8"))
print("== READ ==")
print(json.dumps(d["read"], indent=1))
print("\n== SUPPLEMENTARY ==")
print(json.dumps(d["supplementary_diagnosis"], indent=1))

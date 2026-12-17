import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/kinematic_coverage.json",encoding="utf-8"))
print(json.dumps(d,ensure_ascii=False)[:6000])

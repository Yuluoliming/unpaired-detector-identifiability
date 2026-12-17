import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/readout_Run_H_kneeAmpTrain_s1.json"
d = json.load(open(p, encoding="utf-8"))
print(json.dumps(d, indent=1)[:2500])

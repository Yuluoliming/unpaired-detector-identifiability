
import json
s=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json"))
print("keys",s.keys())
print("benchmark_table",json.dumps(s["benchmark_table"],indent=1)[:5000])

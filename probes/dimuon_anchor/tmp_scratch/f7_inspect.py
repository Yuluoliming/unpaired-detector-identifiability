
import json
s=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json"))
print("benchmark_common_cells",json.dumps(s["benchmark_common_cells"],indent=1)[:2000])
print("row keys",list(s["rows"][0]))
print("n rows",len(s["rows"]))
p=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_delivered.json"))
for arm in p["arms"]:
 a=p["arms"][arm]
 print(arm,"sample mean dmsle",a["delta_mean_log_sq"]["sample_mean"],"boot median",a["delta_mean_log_sq"]["bootstrap_median"])
 print("first cells",a["cells"][:2])

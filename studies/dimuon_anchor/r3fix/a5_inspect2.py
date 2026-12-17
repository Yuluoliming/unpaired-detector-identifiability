
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain_seA_v1_s1.json"))
print("benchmark",json.dumps(d["benchmark"])[:1500])
print("eval new n",len(d["eval"]["new"]))
e=d["eval"]["new"]
print("keys row",list(e[0].keys()))
fb=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json"))
print("family keys",list(fb.keys()))
print("oos",json.dumps(fb["out_of_sample"])[:800])
print("estimator",json.dumps(fb.get("estimator"))[:400])
br=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/benchmark_seed_robustness.json"))
print("bench",json.dumps(br)[:1200])

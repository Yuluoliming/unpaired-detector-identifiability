
import json, os, glob
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json"]:
    print(p, os.path.exists(p))
for p in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*benchmark*.json") + glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*same_est*.json"):
    d = json.load(open(p))
    print("\n==", p)
    print(json.dumps(d, indent=1)[:1200])

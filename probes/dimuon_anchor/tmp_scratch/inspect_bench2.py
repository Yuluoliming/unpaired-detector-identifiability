import json, os
base=r"C:\Users\AhrixMarin\Desktop\otus_rebirth"
d=json.load(open(os.path.join(base,"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json"),encoding="utf-8"))
print(json.dumps(d,ensure_ascii=False,indent=1)[:5000])

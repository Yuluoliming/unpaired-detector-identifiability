import json
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json',encoding='utf-8'))
print(json.dumps(b['paired_bootstrap'],indent=1))

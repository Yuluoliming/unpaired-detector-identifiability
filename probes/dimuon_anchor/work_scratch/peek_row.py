import json
hv = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json"))
r = hv["regions"]["jpsi"]["rows"][0]
print("row keys:", list(r.keys()))
print(json.dumps(r, indent=1))

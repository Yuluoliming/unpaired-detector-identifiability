import json, pathlib
hv = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json").read_text(encoding="utf-8"))
r0 = hv["regions"]["jpsi"]["rows"][0]
print("row keys:", list(r0.keys()))
print("sample row:", json.dumps(r0, indent=1)[:400])

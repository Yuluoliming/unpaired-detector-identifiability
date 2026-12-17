import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json",encoding="utf-8"))
for s in d["regions"]["jpsi"]["slices"]:
    if s.get("abseta")==[0.0,0.6] or s.get("apt") in ([3.5,5.0],[40.0,200.0]):
        print(s.get("abseta"),s.get("apt"),s.get("sigma") or s.get("fit",{}).get("sigma"),s.get("fit",{}).get("sigma"),s.get("n_window"))

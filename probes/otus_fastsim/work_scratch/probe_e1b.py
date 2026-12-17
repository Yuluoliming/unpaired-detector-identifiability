import json
j=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json",encoding="utf-8"))
k=j["shape_a_b"]["ups1s"]["minus"]["3"]
print("keys:", list(k.keys()))
print(json.dumps({x:k[x] for x in k if x!="binonly"},ensure_ascii=False)[:900])
print("--- summary keys:", list(j["summary"].keys()))
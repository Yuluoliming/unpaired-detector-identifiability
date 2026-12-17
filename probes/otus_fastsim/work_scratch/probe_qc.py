import json
j=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json",encoding="utf-8"))
s=j["summary"]
print("max_amplitude:"); print(json.dumps(s["max_amplitude"],ensure_ascii=False)[:1200])
print(); print("z_data_mc:"); print(json.dumps(s["z_data_mc"],ensure_ascii=False)[:1500])
print(); print("inclusive_peaks:"); print(json.dumps(s["inclusive_peaks"],ensure_ascii=False)[:800])
print(); print("mc_inclusive_z:"); print(json.dumps(s["mc_inclusive_z"],ensure_ascii=False)[:600])
fd=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json",encoding="utf-8"))
print(); print("fit_data meta:"); print(json.dumps(fd["meta"],ensure_ascii=False)[:600])
print("bins:",len(fd["bins"]),"nonconv:",sum(1 for b in fd["bins"] if not b.get("converged")))
print("caveats:",json.dumps(fd.get("caveats"),ensure_ascii=False)[:700])
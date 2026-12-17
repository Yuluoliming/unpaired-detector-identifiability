import json, os
base=r"C:\Users\AhrixMarin\Desktop\otus_rebirth"
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v30z_fsr.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v30z_fsr_s1.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v30z_fsr_s2.json"]:
    d=json.load(open(os.path.join(base,p),encoding="utf-8"))
    print("\n==",p)
    print("truth_mass_dev_GeV",json.dumps(d.get("truth_mass_dev_GeV"),ensure_ascii=False))
    for b in d.get("per_bin",[]):
        if b.get("region")=="z":
            print({k:b.get(k) for k in ["region","ieta","ipt","sigma_sim","sigma_meas","mu_sim","mu_meas","n_sim"]})

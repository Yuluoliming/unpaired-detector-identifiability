import json, os
base=r"C:\Users\AhrixMarin\Desktop\otus_rebirth"
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v29_withz.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json"]:
    d=json.load(open(os.path.join(base,p),encoding="utf-8"))
    print(p)
    print("truth_source",d.get("truth_source"),"truth_mass_dev_GeV",d.get("truth_mass_dev_GeV"))
    print("regions",d.get("regions"),"bins_used",d.get("bins_used"))

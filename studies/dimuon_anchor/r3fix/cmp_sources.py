
import json
fr=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_seed40_100.json"))["per_bin"]
hv=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_seed40_100/hist_validation.json"))["regions"]["jpsi"]["rows"]
hr={(r["ieta"],r["ipt"]):r for r in hv}
print("cell  fit_sim  fit_meas  ratio   hv_sim  hv_data  hv_ratio")
for b in fr:
    c=(b["ieta"],b["ipt"]); h=hr.get(c,{})
    print(c, round(b["sigma_sim"]*1000,3), round(b["sigma_meas"]*1000,3), round(b["sigma_sim"]/b["sigma_meas"],4),
          round(h.get("sigma_sim_MeV",0),3), round(h.get("sigma_data_MeV",0),3), round(h.get("ratio",0),4))

import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"))
print(d["delivered_checkpoint"])
for k,v in d["windows"].items():
    g=v["gauge"]; print(k, v["n_data"], round(v["core_data_MeV"],2), round(v["core_sim_MeV"],2),
      {kk:round(vv,4) for kk,vv in g.items()},
      "closed", {kk:round(100*(1-vv),1) for kk,vv in g.items()})

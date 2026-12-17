# -*- coding: utf-8 -*-
import json,yaml
fix={
"fwhm_model":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json","path":["models","order_2","fwhm_sim_MeV"]},
"fwhm_data_order1":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json","path":["models","order_1","fwhm_data_MeV"]},
"fwhm_data_order2":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json","path":["models","order_2","fwhm_data_MeV"]},
"fwhm_data_order3":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json","path":["models","order_3","fwhm_data_MeV"]},
"fwhm_model_gauss":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json","path":["models","order_1","gauss_fwhm_sim_MeV"]},
"fwhm_data_gauss":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json","path":["models","order_1","gauss_fwhm_data_MeV"]},
"arm_deficit_min":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/gate_a_verdict.json","path":["per_arm","prior_truth","mean_deficit_pct"]},
"arm_deficit_max":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/gate_a_verdict.json","path":["per_arm","tail002","mean_deficit_pct"]},
}
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
for k,v in fix.items():
    if k in q:
        q[k]={"category":"result" if k in ("fwhm_model","fwhm_data_order1","fwhm_data_order2","fwhm_data_order3","fwhm_model_gauss","fwhm_data_gauss","arm_deficit_min","arm_deficit_max") else q[k].get("category","derived"),
              "description":q[k].get("description",""),
              "source":v}
json.dump(q,open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k,v in fix.items():
    y["quantities"][k]["source"]=v
    y["quantities"][k]["category"]="result"
open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml","w",encoding="utf-8").write(yaml.safe_dump(y,allow_unicode=True,sort_keys=False,width=200))
print("patched",len(fix))

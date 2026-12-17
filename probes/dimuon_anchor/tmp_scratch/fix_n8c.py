# -*- coding: utf-8 -*-
import yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
y["quantities"]["tail_008"]={"category":"input","description":"tail fraction arm 0.08","source":{"kind":"text","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/tail_sweep.json","pattern":"\"f_tail\": \"(0\\.08)\"","group":1,"unique":True}}
y["quantities"]["closure_median_pct"]={"category":"derived","description":"median closure relative uncertainty, percent","expr":"q[\"closure_median_rel_unc\"]*100"}
y["quantities"]["n_highpt_usable"]={"category":"result","description":"number of usable anchor cells in the 40-200 GeV pT bin","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json","path":["cells"],"where":{"ipt":4,"usable":True},"count":True}}
n=0
for o in y["occurrences"]:
    q=o["quantity"]; t=o["text"]
    if q=="closure_hist_pass" and t=="30": o["quantity"]="closure_soft_pass"; n+=1
    elif q=="tail_pass_008" and t=="0.08": o["quantity"]="tail_008"; n+=1
    elif q=="closure_median_rel_unc" and t=="1.7": o["quantity"]="closure_median_pct"; n+=1
    elif q=="n_highpt_cells" and t=="three": o["quantity"]="n_highpt_usable"; n+=1
open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml","w",encoding="utf-8").write(yaml.safe_dump(y,allow_unicode=True,sort_keys=False,width=200))
print("patched",n)

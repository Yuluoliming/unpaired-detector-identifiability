# -*- coding: utf-8 -*-
import yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
y["quantities"]["closure_seed_pct"]={"category":"derived","description":"median closure uncertainty including seed scatter, percent","expr":"float(q[\"closure_seed_rel_unc\"])*100"}
n=0
for o in y["occurrences"]:
    if o["quantity"]=="closure_seed_rel_unc" and o["text"]=="5.3":
        o["quantity"]="closure_seed_pct"; n+=1
open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml","w",encoding="utf-8").write(yaml.safe_dump(y,allow_unicode=True,sort_keys=False,width=200))
print("patched",n)

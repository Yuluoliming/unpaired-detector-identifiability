# -*- coding: utf-8 -*-
import yaml
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml"; d=yaml.safe_load(open(p,encoding="utf-8"))
n=0
for o in d["occurrences"]:
    if o["quantity"]=="ensemble_max_ratio" and o["text"]=="1.638":
        o["quantity"]="two_truth_max_ratio"; n+=1
open(p,"w",encoding="utf-8").write(yaml.safe_dump(d,allow_unicode=True,sort_keys=False,width=200))
print("changed",n)

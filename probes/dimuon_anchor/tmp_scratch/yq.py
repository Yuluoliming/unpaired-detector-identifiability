# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
qs=d["quantities"]
for k in sorted(qs):
    if any(t in k for t in ["truth_pairs","injection","closure","n_train","n_params","ten_percent","eta_edge","training_steps","nuisance","tail_prior","ups_"]):
        print(k,"|",qs[k].get("category"),"|",qs[k].get("value",qs[k].get("expr","")))

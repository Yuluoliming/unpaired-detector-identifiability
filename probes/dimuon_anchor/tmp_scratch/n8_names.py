# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
qs=list(d["quantities"])
print(len(qs),len(d["occurrences"]))
for k in qs:
    if any(t in k for t in ["closure","gauge","heldout","jpsi","psi2s","ups","n_train","reference","median_anchor","fwhm","anchor_err","scaling","flat","cond_"]):
        print(k, "|", d["quantities"][k].get("category"), "|", (d["quantities"][k].get("description") or "")[:70])

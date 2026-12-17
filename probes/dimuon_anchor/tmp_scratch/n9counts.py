# -*- coding: utf-8 -*-
import json,collections,yaml
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
c=collections.Counter()
for r in d["results"]:
    if r["section"]=="Closure and its limits": c[r["status"]]+=1
print(c)
m=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
# count map occurrences with quantity in N9 q
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n9_q.json",encoding="utf-8"))
q["injection_width_rise_controlled"]=1; q["train12_rows"]=1
n=sum(1 for o in m["occurrences"] if o["quantity"] in q)
print("N9 mapped",n,"total",len(m["occurrences"]),"q",len(m["quantities"]))

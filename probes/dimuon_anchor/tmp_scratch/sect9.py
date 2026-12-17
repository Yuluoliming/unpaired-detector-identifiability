# -*- coding: utf-8 -*-
import json,collections
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
c=collections.Counter()
for r in d["results"]:
    if r["status"]=="UNMAPPED": c[r["section"]]+=1
print(c)
# N9 coverage
ids=set("occ_%04d"%i for i in range(615,717))|{"occ_1048"}
seen=set()
for r in d["results"]:
    pass
import yaml
m=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
mapped=set()
for o in m["occurrences"]:
    pass
print("mapped occ total",len(m["occurrences"]))
# check N9 statuses by looking at section 'Closure and its limits'
c2=collections.Counter()
for r in d["results"]:
    if r["section"]=="Closure and its limits": c2[r["status"]]+=1
print(c2)

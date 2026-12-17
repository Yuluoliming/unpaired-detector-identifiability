# -*- coding: utf-8 -*-
import json
m=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_map.json",encoding="utf-8")); m["occ_0473"]=["closure_soft_pass","auto"]
json.dump(m,open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_map.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print(len(m))
# check mapped quantity names against qspec + existing yaml
import yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
sup=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n5n6_supp.json",encoding="utf-8"))
have=set(y["quantities"])|set(q)|{v[0] for v in sup.values()}
miss=sorted({v[0] for v in m.values() if v[0] not in have})
print("missing quantities:",miss)

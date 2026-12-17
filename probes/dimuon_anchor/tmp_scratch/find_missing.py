# -*- coding: utf-8 -*-
import json,csv
m=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_map.json",encoding="utf-8"))
want=["occ_%04d"%i for i in list(range(418,482))+list(range(548,583))+list(range(583,615))+list(range(1040,1048))]
print("missing",[w for w in want if w not in m])
print("extra",[k for k in m if k not in want])
rows={r["occ_id"]:r for r in csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline=""))}
for w in [x for x in want if x not in m]: print(w,rows.get(w))

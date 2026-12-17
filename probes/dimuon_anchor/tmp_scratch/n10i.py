import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json",encoding="utf-8"))
print(json.dumps(d,ensure_ascii=False)[:7000])

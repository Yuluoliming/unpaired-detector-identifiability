import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/m3_anchors.json',encoding='utf-8'))
for e in d:
 if e['quantity']=='roundtrip_bound': print(e['occ_id'],repr(e['anchor']))

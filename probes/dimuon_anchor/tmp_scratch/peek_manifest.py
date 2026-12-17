import json
d=json.load(open('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/manifest.json'))
print(d.keys())
print(json.dumps(d,indent=1)[:3000])

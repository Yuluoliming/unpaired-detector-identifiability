import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/protocol_matched_benchmark.json"))
print(d.keys())
print(json.dumps(d['fits'][0],indent=1)[:800])
print(json.dumps(d.get('table1_family'),indent=1)[:300])
print(json.dumps(d.get('old_published_version'),indent=1)[:300])

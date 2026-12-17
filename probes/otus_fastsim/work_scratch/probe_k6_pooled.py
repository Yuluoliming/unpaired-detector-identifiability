import json
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
r = k6['resonances']['jpsi']
pl = r['pooled']
print(type(pl), len(pl))
print(json.dumps(pl[:1] if isinstance(pl, list) else pl, ensure_ascii=False, indent=1)[:2500])
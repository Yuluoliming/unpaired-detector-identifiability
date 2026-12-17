import json
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
r = k6['resonances']['jpsi']
c = [x for x in r['cells'] if x['label']=='e0p2'][0]
print(json.dumps(c['anchor_ratio'], ensure_ascii=False, indent=1))
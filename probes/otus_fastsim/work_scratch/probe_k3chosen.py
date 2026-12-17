import json
k3 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json'))
print(json.dumps(k3.get('chosen'), ensure_ascii=False, indent=1)[:2000])
print('rules', json.dumps(k3.get('rules'), ensure_ascii=False)[:800])
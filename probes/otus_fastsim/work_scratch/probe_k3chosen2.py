import json
k3 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json'))
print('top keys', list(k3.keys()))
for k in k3:
    v = k3[k]
    if k != 'runs':
        print('--', k, ':', json.dumps(v, ensure_ascii=False)[:900])
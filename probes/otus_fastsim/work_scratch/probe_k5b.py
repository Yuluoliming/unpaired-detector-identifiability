import json
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
node = k5['kinematics']['psi2s']
print('region', node['region'], 'storage_filter', json.dumps(node['storage_filter'], ensure_ascii=False))
sn = node['sides']['noFSR']
print('side keys', list(sn.keys()))
print(json.dumps(sn, ensure_ascii=False, indent=1)[:2500])
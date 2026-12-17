import json
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'
d=json.load(open(p))
print(list(d.keys()))
f=d.get('fisher',{})
print('fisher keys',list(f.keys()))
for k,v in f.items():
    if 'npz' in str(k).lower():
        print('KEY',k)
        print(json.dumps(v,indent=1)[:4000])
print('theta0',json.dumps(d.get('theta0'),indent=1)[:1000])
print('selection keys',list(d.get('selection',{}).keys())[:20])

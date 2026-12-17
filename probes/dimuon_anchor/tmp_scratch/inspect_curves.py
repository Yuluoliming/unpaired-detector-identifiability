import json
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json'))
print(list(s.keys()))
for k in s:
    if 'curve' in k or 'npz' in k:
        print(k, type(s[k]), list(s[k])[:10] if isinstance(s[k],dict) else len(s[k]))
print('npz_curve first keys', list(s.get('npz_curve',{}).keys())[:10])
for k in ['4','5','6','8','10','12','14','16','18','19']:
    row=s.get('npz_curve',{}).get(k)
    print(k,row)
print('analytic_curve 4',s.get('analytic_curve',{}).get('4'))
print('analytic_saturation',s.get('analytic_saturation'))

import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',encoding='utf-8'))
cs=[c for c in d['cells'] if c.get('usable')]
print(len(cs), min(c['err_meas_pct'] for c in cs), max(c['err_meas_pct'] for c in cs))
print(sorted([(c['err_meas_pct'],c.get('region'),c.get('ieta'),c.get('ipt')) for c in cs],reverse=True)[:8])

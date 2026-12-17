import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for k in ['z_reweight_bound_pct','numeric_agreement_tolerance_pct','agreement_tolerance_pct','five_check_gate','family_advantage_ratio']:
 print(k,json.dumps(d['quantities'][k],ensure_ascii=False))
aj=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',encoding='utf-8'))
print('sel keys',list(aj['selection'])[:20])
print('sel4',json.dumps(aj['selection'].get('analytic_theta0|abs1pct|k4'),indent=1))
print('all20 keys',list(aj.get('all20',{}))[:10])
print('a20',json.dumps(aj['all20']['analytic_theta0'],indent=1)[:800])
mp=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json',encoding='utf-8'))
print('matched keys',list(mp)); print(json.dumps(mp.get('rows',mp)[0] if isinstance(mp.get('rows'),list) else mp,indent=1)[:1200])

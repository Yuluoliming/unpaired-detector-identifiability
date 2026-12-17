import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
print(json.dumps(d['closure'],indent=1))
print(json.dumps(d['closure_by_region'],indent=1)[:4000])
d2=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json'))
print('highpt',json.dumps(d2['highpt_seed_scatter'],indent=1)[:1500])
print('fisher_proj',json.dumps(d2['fisher_projection'],indent=1)[:1800])


import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_reconcile.json'))['expansion_point']
print(json.dumps({k:v for k,v in d.items() if k!='width_ratio_fitted_over_theta0'}, indent=1))
print('width ratio:', d['width_ratio_fitted_over_theta0']['median'], d['width_ratio_fitted_over_theta0']['min'], d['width_ratio_fitted_over_theta0']['max'])

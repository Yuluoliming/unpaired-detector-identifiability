
import json
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
print('fitted 19 measured:', b['fisher_subsets'].get('analytic_fitted|19_usable|measured'))
print('theta0 19 measured:', b['fisher_subsets'].get('analytic_theta0|19_usable|measured',{}).get('marginal_pct'))
print('keys fisher_subsets sample:', [k for k in b['fisher_subsets'] if 'fitted' in k][:8])

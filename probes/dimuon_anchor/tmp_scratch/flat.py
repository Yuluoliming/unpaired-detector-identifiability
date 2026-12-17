import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json',encoding='utf-8'))
c=d['configs']['analytic_fitted']['ratios']
for k in ['4','5']:
    print(k,c[k].get('best_over_floor'),c[k].get('median_over_floor'))

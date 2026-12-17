import json
p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json'))
print('paper_claims',json.dumps(p['paper_claims'],indent=1))
for cfg in ['npz_curve','analytic_curve']:
    print('---',cfg)
    for k,v in p[cfg].items():
        print(k, json.dumps(v))
print('analytic_saturation',json.dumps(p['analytic_saturation'],indent=1))
print('npz_saturation',json.dumps(p['npz_saturation'],indent=1))
q=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json'))
print('anchor',json.dumps(q['anchor'],indent=1))
print('common_mode',json.dumps(q['common_mode'],indent=1))
print('tail',json.dumps(q['tail'],indent=1))
print('cells[0] keys', list(q['cells'][0].keys()))

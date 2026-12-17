import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
fs=a['fisher_subsets']
for k in fs:
    if 'no_40_200' in k or '19_usable' in k:
        v=fs[k]
        print(k, 'marg', [round(x,4) for x in v['marginal_pct']], 'condJ', round(v['cond_Jn'],1), 'condF', round(v['cond_F'],1))

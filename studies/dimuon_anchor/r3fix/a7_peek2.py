
import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
print('--- selection ---')
for k,v in a['selection'].items():
    print('%-42s k=%d best=%.6g median=%.6g worst=%.3g' % (k, v['k'], v['best'], v['median'], v['worst']))
print()
print('--- all20 ---')
print(json.dumps(a['all20'], indent=1)[:1500])

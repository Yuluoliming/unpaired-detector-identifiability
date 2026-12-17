
import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
print(list(a['meta'].keys()))
print({k:a['meta'][k] for k in a['meta'] if k not in ('inputs','created','wall_s')})

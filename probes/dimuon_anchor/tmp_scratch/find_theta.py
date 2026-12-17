import json
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/parameter_posterior.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angular_mass_scale.json']:
    d=json.load(open(p)); print('FILE',p)
    def walk(o,pre=''):
        if isinstance(o,dict):
            for k,v in o.items():
                if 'theta' in k.lower() or 'ref' in k.lower() or 'corr' in k.lower():
                    print(pre+k, json.dumps(v)[:500])
                walk(v,pre+k+'.')
        elif isinstance(o,list):
            pass
    walk(d)

import json, hashlib, numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_2_gen_donor.json'))
for tag in ('comparison_gen_donor','comparison_reco_donor'):
    c=d[tag]['per_cell']['18']
    print(tag,'cell18', json.dumps({k:c[k] for k in c if k not in ('at_bound_o','at_bound_e')}, indent=1))
    print('  at_bound', c.get('at_bound_o'), c.get('at_bound_e'))
h=hashlib.sha256(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_gendor_nominal.npz','rb').read()).hexdigest()
print('sha256', h)
print('json size', len(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_2_gen_donor.json','rb').read()))
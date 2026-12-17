import json
v2=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json',encoding='utf-8'))
c=v2['data_tables']['jpsi']['cells']['e0_p2']
print('V2 jpsi cell keys', list(c.keys()))
print('nominal keys', list(c['nominal'].keys()))
print('params', c['nominal']['params'])
print('errors', c['nominal']['errors'])
print('yields', c['nominal'].get('yields'))
u=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json',encoding='utf-8'))
uc=u['cells']['ups1s']
print('U4 ups cells', list(uc.keys())[:3])
k=list(uc.keys())[0]
print('U4 ups params', uc[k]['nominal']['params'], 'yields', uc[k]['nominal'].get('yields'), 'at_bound', uc[k]['nominal'].get('at_bound'))
v3=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V3_z_errors.json',encoding='utf-8'))
print('V3 keys', list(v3.keys()))
print(json.dumps(v3.get('cells',{}).get('e0_p4',{}),indent=1)[:1200])
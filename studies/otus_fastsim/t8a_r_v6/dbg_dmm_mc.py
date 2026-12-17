import sys, json
sys.stdout.reconfigure(encoding='utf-8')
e=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json',encoding='utf-8'))
m=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json',encoding='utf-8'))
d=e['z_bin_by_bin_data_minus_mc']
# where does stored dmm_mc match among the 4 eta values?
mc={(b['category'],b['role'],b['eta_idx'],b['phi_idx']):b for b in m['bins'] if b.get('phi_idx') is not None}
print('n mc map',len(mc))
cnt={}
examples={}
for row in d:
    cat,role,eta,phi=row['category'],row['role'],row['eta_idx'],row['phi_idx']
    stored=row['dmm_mc']
    match=[e2 for e2 in range(4) if abs(stored-mc[(cat,role,e2,phi)]['dmm'])<1e-15]
    cnt[(eta,tuple(match))]=cnt.get((eta,tuple(match)),0)+1
    if (eta,tuple(match)) not in examples:
        examples[(eta,tuple(match))]=(cat,role,phi,stored,[mc[(cat,role,e2,phi)]['dmm'] for e2 in range(4)])
for k,v in cnt.items(): print('stored eta',k[0],'matches',k[1],'count',v)
for k,v in examples.items(): print(k,'->',v)
print('first 12 mc bin keys:', [(b['category'],b['role'],b['eta_idx'],b['phi_idx']) for b in m['bins'][:12]])

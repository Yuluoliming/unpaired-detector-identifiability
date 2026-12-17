import shutil, yaml
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
shutil.copyfile(p,p+'.bak_f4')
d=yaml.safe_load(open(p,encoding='utf-8'))
before=len(d['occurrences'])
occ=[]
removed=[]
for o in d['occurrences']:
    q=o['quantity']
    if q.startswith('post_'):
        removed.append(q); continue
    if q=='four_parameter_analysis' and 'linear-Gaussian inverse problem for the four parameters' in o.get('anchor',''):
        removed.append('four_parameter_analysis(deleted)'); continue
    if q=='pronoun_one' and 'The same conclusion follows from the calibration-level' in o.get('anchor',''):
        o['anchor']='parameter of known size, not an unidentifiable one.'
        o['nth']=1
    occ.append(o)
d['occurrences']=occ
for q in ['post_a0_sd','post_b_sd','post_eta_sd','post_phi_sd','post_a0_rel_pct','post_b_rel_pct','post_eta_rel_pct','post_phi_rel_pct','post_corr_b_phi']:
    if q in d['quantities']:
        d['quantities'][q]['retired']=True
        d['quantities'][q]['retired_reason']='paragraph removed from paper/main.tex in round 4 (F4): the values are the withdrawn npz numerical Jacobian with a flat 0.43% error, not an independent analysis'
yaml.safe_dump(d,open(p,'w',encoding='utf-8'),allow_unicode=True,sort_keys=False,width=100000)
print('occurrences',before,'->',len(occ),'removed',removed)

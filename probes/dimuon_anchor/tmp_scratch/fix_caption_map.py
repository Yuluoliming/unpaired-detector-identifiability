import shutil, yaml
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
shutil.copy2(p, p+'.bak_round4')
d=yaml.safe_load(open(p, encoding='utf-8'))
regions={'ref_jpsi':('jpsi','median_model_over_data','delivered mass-response model/data median ratio, J/psi'),
         'ref_psi2s':('psi2s','median_model_over_data','delivered mass-response model/data median ratio, psi(2S)'),
         'ref_ups':('ups1s','median_model_over_data','delivered mass-response model/data median ratio, Upsilon(1S)'),
         'chi2_jpsi':('jpsi','chi2_ndf','chi2/ndf of the delivered mass-response comparison, J/psi'),
         'chi2_psi2s':('psi2s','chi2_ndf','chi2/ndf of the delivered mass-response comparison, psi(2S)'),
         'chi2_ups':('ups1s','chi2_ndf','chi2/ndf of the delivered mass-response comparison, Upsilon(1S)'),
         'caption_bins':('jpsi','n_bins','bins in the delivered mass-response comparison')}
for name,(reg,key,desc) in regions.items():
    q=d['quantities'][name]
    q['description']=desc
    q['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_mass_response_v26.json',
                 'path':['regions',reg,key]}
anchors={
 'ref_jpsi':('d background. Median model/data ratios are 1.053, 1.011 and 1.012, with $\\chi^2/\\mathrm{ndf}$ of 20.8,','1.053'),
 'ref_psi2s':('n model/data ratios are 1.053, 1.011 and 1.012, with $\\chi^2/\\mathrm{ndf}$ of 20.8, 4.3 and','1.011'),
 'ref_ups':('s are 1.053, 1.011 and 1.012, with $\\chi^2/\\mathrm{ndf}$ of 20.8, 4.3 and 2.3 over 50 bins. The $J/\\psi$','1.012'),
 'chi2_jpsi':('with $\\chi^2/\\mathrm{ndf}$ of 20.8, 4.3 and 2.3 over 50 bins. The $J/\\psi$ value is dominated','20.8'),
 'chi2_psi2s':('of 20.8, 4.3 and 2.3 over 50 bins. The $J/\\psi$ value is dominated by','4.3'),
 'chi2_ups':('20.8, 4.3 and 2.3 over 50 bins. The $J/\\psi$ value is dominated by the tail','2.3'),
 'caption_bins':('2.3 over 50 bins. The $J/\\psi$ value is dominated by the tail mismatch','50')}
seen=set()
for o in d['occurrences']:
    if o['quantity'] in anchors:
        a,t=anchors[o['quantity']]
        o['anchor']=a; o['text']=t; seen.add(o['quantity'])
print('updated',len(seen),sorted(seen))
assert seen==set(anchors)
with open(p,'w',encoding='utf-8') as f:
    yaml.safe_dump(d,f,allow_unicode=True,sort_keys=False,width=100000)

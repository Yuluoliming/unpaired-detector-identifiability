import yaml
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
d=yaml.safe_load(open(p,encoding='utf-8'))
for o in d['occurrences']:
    if o['quantity']=='ref_jpsi':
        o['anchor']='background. Median model/data ratios are 1.053, 1.011 and 1.012, with'
    if o['quantity']=='chi2_jpsi':
        o['anchor']='with $\\chi^2/\\mathrm{ndf}$ of 20.7, 4.3 and 2.3 over 50 bins. The $J/\\psi$ value is dominated'
        o['text']='20.7'
for o in d['occurrences']:
    if o['quantity'] in ('ref_psi2s','ref_ups','chi2_psi2s','chi2_ups','caption_bins'):
        o['anchor']=o['anchor'].replace('20.8','20.7')
yaml.safe_dump(d,open(p,'w',encoding='utf-8'),allow_unicode=True,sort_keys=False,width=100000)
print('ok')
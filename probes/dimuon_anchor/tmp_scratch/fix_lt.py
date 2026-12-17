import yaml
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
d=yaml.safe_load(open(p,encoding='utf-8'))
n=0
for o in d['occurrences']:
    if o['quantity']=='z_reweight_bound_pct' and o.get('round')=='le':
        o['round']='lt'; n+=1
print('changed',n)
yaml.safe_dump(d,open(p,'w',encoding='utf-8'),sort_keys=False,allow_unicode=True,width=1000)

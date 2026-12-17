import json,yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
def val(k):
 q=d['quantities'][k]
 if 'expr' in q: return eval(q['expr'],{'q':lambda x: val(x),'min':min,'max':max,'abs':abs,'len':len})
 s=q['source']; x=json.load(open(s['file'],encoding='utf-8'))
 for p in s['path']: x=x[p]
 return x
for k in ['z_prior_seed_pass_0','z_prior_seed_pass_1','z_prior_seed_pass_2','noz_position_pass_0','noz_position_pass_1','noz_position_pass_2','z_position_gain_0','z_position_gain_1','z_position_gain_2']:
 print(k,val(k))

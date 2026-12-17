import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for k in ['train12_slope','train_hist_slope','closure_soft_pass']:
 print('##',k); print(json.dumps(d['quantities'].get(k),ensure_ascii=False,indent=1))
for o in d['occurrences']:
 if o['quantity'] in ('train12_slope','train_hist_slope','closure_soft_pass'): print('OCC',o['quantity'],o.get('text'),repr(o.get('anchor','')[:120]))

import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for o in d['occurrences']:
 if o.get('mode'): print(o['quantity'],o['mode'],o.get('reason'),repr(o.get('text')))

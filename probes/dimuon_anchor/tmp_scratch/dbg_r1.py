import yaml
p=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
i=p.find('train in 80')
print(repr(p[i-120:i+150]))
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml.bak_r1',encoding='utf-8'))
for o in d['occurrences']:
 if '120~s' in o.get('anchor',''):
  print('ANCHOR',o['quantity'],repr(o['anchor']))
  break

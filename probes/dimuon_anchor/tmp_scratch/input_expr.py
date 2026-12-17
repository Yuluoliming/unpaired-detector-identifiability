import yaml
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
n=0
for q,v in m['quantities'].items():
    if v.get('category')=='input' and 'expr' in v:
        print(q, v['expr'][:80]); n+=1
print('N',n)

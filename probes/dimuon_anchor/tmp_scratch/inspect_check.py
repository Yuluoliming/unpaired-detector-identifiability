import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
print(d.keys())
for k,v in d.items():
    if not isinstance(v,(list,dict)): print(k,v)
print('occ list len',len(d.get('occurrences',[])))
print('summary',d.get('summary'))

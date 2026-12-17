import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
print(d.keys())
for k in d:
 if isinstance(d[k],list):
  for r in d[k]:
   if r.get('status') in ('STALE_ANCHOR','UNMAPPED'):
    print(r)

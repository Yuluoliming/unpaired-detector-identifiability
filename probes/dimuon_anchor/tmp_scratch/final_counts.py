import json, collections
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
c=collections.Counter((r['section'],r['status']) for r in d['results'])
for k,v in sorted(c.items()): print(k,v)
print('tot',collections.Counter(r['status'] for r in d['results']))

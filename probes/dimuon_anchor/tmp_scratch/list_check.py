import json
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json'))
from collections import Counter
print(Counter(x['status'] for x in r['results']))
for st in ['MISMATCH','UNMAPPED','UNSOURCED','SOURCE_ERROR']:
 print('\n##',st)
 for x in r['results']:
  if x['status']==st:
   print(x.get('line'),x.get('quantity'),repr(x.get('text')),'|',(x.get('anchor') or '')[:80], '|', x.get('detail','')[:160])

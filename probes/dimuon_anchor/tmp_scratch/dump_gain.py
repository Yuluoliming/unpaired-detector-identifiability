import json
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
for x in r['results']:
 if x.get('quantity','').startswith('z_position_gain'): print(x['quantity'],x.get('computed'),x.get('status'),x.get('text'))

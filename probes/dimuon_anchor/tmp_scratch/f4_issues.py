import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json'))
print('UNMAPPED'); [print(x) for x in d['unmapped']]
print('STALE')
for x in d['results']:
    if x.get('status')=='STALE_ANCHOR': print(x.get('quantity'),x.get('text'),x.get('section'),x.get('detail'))

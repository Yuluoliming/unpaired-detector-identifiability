import json
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json'))
for st in ['MISMATCH','SOURCE_ERROR','STALE_ANCHOR']:
    print('==',st)
    for x in r['results']:
        if x['status']==st:
            print(x.get('line'),x.get('text'),x.get('quantity'),x.get('detail'))
print('UNMAPPED sample')
for x in r['unmapped'][:30]: print(x['line'],x['text'],x['section'],x['env'])

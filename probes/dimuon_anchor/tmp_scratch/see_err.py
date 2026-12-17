import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
for r in d['results']:
    if r['status'] in ('SOURCE_ERROR','STALE_ANCHOR'):
        print(r)

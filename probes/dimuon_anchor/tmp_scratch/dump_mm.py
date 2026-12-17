import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
for r in d['results']:
    if r['status']=='MISMATCH':
        print('---')
        for k in ['quantity','section','line','text','anchor','paper_value','computed','source','note','description']:
            if k in r: print(k,':',str(r[k])[:400])

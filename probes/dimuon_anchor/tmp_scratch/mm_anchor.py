import yaml, json
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
mm={(r['quantity'],r['section'],r['line']):r for r in d['results'] if r['status']=='MISMATCH'}
for o in m['occurrences']:
    key=(o.get('quantity'),o.get('section'),o.get('line'))
    if key in mm:
        a=o.get('anchor','')
        print('---',key,'text',o.get('text'))
        print('ANCHOR:',a[:180].replace('\n',' '))

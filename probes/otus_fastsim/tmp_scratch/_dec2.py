import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_decision_demo.json', encoding='utf-8'))
for r in d['models']:
    ds=r.get('dataset','')
    if 'sim12353' in ds:
        print(r['name'], '| rank', r.get('rank'), '|', r.get('verdict'))
        print('   rel:', {k:v for k,v in (r.get('relative_pass') or {}).items()})
        print('   abs:', {k:v for k,v in (r.get('absolute_pass') or {}).items()})
        print('   n_pass', r.get('n_pass_conditions'), 'c5:', (r.get('c5') or {}).get('pass'), 'c5_records', (r.get('c5') or {}).get('records'))
print('ranking', d['ranking'])
print('notes', json.dumps(d.get('notes'), ensure_ascii=False)[:800])

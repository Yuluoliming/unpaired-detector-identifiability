import json,sys
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_dataset_build.json',encoding='utf-8'))
print('top:',list(d.keys()))
print('n_records',d.get('n_records'),'ok',d.get('n_records_ok'),'blocked',d.get('n_records_blocked'))
print('totals',json.dumps(d.get('totals'),ensure_ascii=False))
print('blocked_list',json.dumps(d.get('blocked'),ensure_ascii=False)[:500])
for k,r in d.get('records',{}).items():
    print('REC',k,'keys:',list(r.keys()))
    print(json.dumps({kk:r[kk] for kk in r if kk not in ('golden_summary',)},ensure_ascii=False)[:1400])
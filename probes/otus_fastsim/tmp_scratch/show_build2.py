import json
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_dataset_build.json',encoding='utf-8'))
r=d['records']['12354_TTbar']
print('transfer:',json.dumps(r['transfer'],ensure_ascii=False))
print('output:',json.dumps(r['output'],ensure_ascii=False)[:600])
print('golden_med_sigma68:',json.dumps(r['golden_med_sigma68'],ensure_ascii=False)[:900])
print('self_checks:',json.dumps(r['self_checks'],ensure_ascii=False)[:800])
print('checks:',json.dumps(r['checks'],ensure_ascii=False)[:500])
print('golden_recompute:',json.dumps(r['golden_recompute'],ensure_ascii=False)[:500])
sc=r['spot_check']; print('spot_check keys:',list(sc) if isinstance(sc,dict) else type(sc)); print(json.dumps(sc,ensure_ascii=False)[:600])
for k in d['records']:
    m=json.load(open('D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1/'+k+'/manifest.json',encoding='utf-8'))
    print(k,'manifest keys:',[x for x in m if x not in ('columns','shards','new_columns')][:40])
    print('  source keys:',list(m['source'].keys()))
    print('  selection_counts:',json.dumps(m.get('selection_counts'),ensure_ascii=False)[:300])
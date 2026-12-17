
import json
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_b0_crossprocess.json',encoding='utf-8'))
r=d['records'][0]
for k in ('files','manifest','golden','cut','truth_stats','b0_stats','flags','n_nonfinite','b0_vs_truth','truth_vs_12353_val'):
    v=r[k]
    s=json.dumps(v,ensure_ascii=False)
    print(k,'=',s[:600])
print('--- cell_table comparisons:', sorted(set(c['comparison'] for c in d['cell_table'])))
print('--- counts per comparison:', {cmp:sum(1 for c in d['cell_table'] if c['comparison']==cmp) for cmp in set(c['comparison'] for c in d['cell_table'])})
tv=[c for c in d['cell_table'] if c['comparison']=='truth_vs_12353_val']
print('truth_vs sample:', json.dumps(tv[0],ensure_ascii=False)[:600])
print('summary.per_record:', json.dumps(d['summary']['per_record'],ensure_ascii=False)[:900])

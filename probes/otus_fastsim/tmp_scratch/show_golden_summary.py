import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_dataset_build.json',encoding='utf-8'))
print('repo_head_at_build',d.get('repo_head_at_build'))
print('reference',json.dumps(d.get('reference_dataset'),ensure_ascii=False))
for k,r in d['records'].items():
    g=r['golden_med_sigma68']
    print(k,'variants',list(g) if g else None)
    for v in (g or {}):
        print('  ',v,'all',g[v]['all']['N'],g[v]['all']['med'],g[v]['all']['sigma68'],'cell0',g[v]['cell_0']['N'],g[v]['cell_0']['med'],g[v]['cell_0']['sigma68'])
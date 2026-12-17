import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/results_baselines_v1.json', encoding='utf-8'))
print(sorted(d.keys()))
print('git', d.get('git_commit'))
print('dataset', d.get('dataset'), 'split', d.get('split'))
for m in d['models']:
    print('---', m.get('label') or m.get('name'), 'sha', (m.get('model') or {}).get('sha256','')[:12])
    for k,v in m['results'].items():
        print('  ', k, json.dumps(v)[:200])


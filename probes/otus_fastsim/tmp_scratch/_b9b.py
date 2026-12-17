import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/results_baselines_v1.json', encoding='utf-8'))
print(type(d['results']), len(d['results']))
print(json.dumps(d['models'], ensure_ascii=False)[:800])
r=d['results']
if isinstance(r, list):
    print(json.dumps(r[0], ensure_ascii=False)[:1500])
else:
    k0=list(r)[0]; print(k0, json.dumps(r[k0], ensure_ascii=False)[:1500])
print('notes', json.dumps(d.get('notes'), ensure_ascii=False)[:600])
print('timing', json.dumps(d.get('timing'))[:300])


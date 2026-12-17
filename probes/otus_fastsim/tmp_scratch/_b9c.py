import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/results_baselines_v1.json', encoding='utf-8'))
rows={}
for r in d['results']:
    key=(r['model'], r['backend'], r.get('device'), r.get('thread_mode') or '')
    rows.setdefault(key,{})[r['batch']]=r['muons_per_s_median']
for key in sorted(rows):
    b=rows[key]
    print('|'.join(map(str,key)), '|', ' '.join(f"{k}:{b[k]:.3e}" for k in sorted(b)))
print()
# 1e6 table
for m in ('B0','B0phi','B0e','B5'):
    vals={}
    for r in d['results']:
        if r['model']==m and r['batch']==1000000:
            lab=(r['backend'], r.get('device'), r.get('thread_mode'))
            vals[str(lab)]=r['muons_per_s_median']
    print(m, json.dumps(vals))
print('env', json.dumps(d['environment'])[:600])
print('hw', str(d.get('hardware_json'))[:300])


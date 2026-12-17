import json, collections
d = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_old_repro.json'))
print('summary keys:', list(d['upstream_comparison']['summary'].keys()))
for k, v in d['upstream_comparison']['summary'].items():
    print(k, type(v), (list(v.keys())[:5] if isinstance(v, dict) else v))
print()
lp = d['legacy_problem_list']
for reg, items in lp.items():
    c = collections.Counter(t for it in items for t in it['tags'])
    print(reg, 'cells flagged:', len(items), 'tag counts:', dict(c))
print()
print(json.dumps(d['regions'], indent=1)[:1200])

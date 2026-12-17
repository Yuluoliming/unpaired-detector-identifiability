import json
d = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_old_repro.json'))
s = d['upstream_comparison']['summary']
for reg in ['jpsi','psi2s','ups1s','z']:
    k = list(s[reg].keys())[0]
    print(reg, k, json.dumps(s[reg][k])[:600])
print()
print([it['cell'] for it in d['cells']['z']])

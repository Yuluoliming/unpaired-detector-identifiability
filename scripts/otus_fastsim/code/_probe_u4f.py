import json
d = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_old_repro.json'))
print('jpsi cell keys', list(d['cells']['jpsi'][0].keys()))
print('z cell[0]', json.dumps(d['cells']['z'][0])[:700])
print('n z', len(d['cells']['z']))

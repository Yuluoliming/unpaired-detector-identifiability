import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/stale_full.json',encoding='utf-8'))
for e in d:
 print('\n#',e['i'],e['q'],repr(e['text']),e['sec'])
 for j,c in enumerate(e['cands']): print(j,repr(c['anchor']))

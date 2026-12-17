
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
print('keys', list(d))
print('pt_edges', d['pt_edges']); print('eta_edges', d['eta_edges'])
print('selection', d['selection']); print('regions', d['regions'])
print('fit_errors', str(d['fit_errors'])[:300])
for k in d:
    v=d[k]
    if isinstance(v,(list,dict)):
        print('---',k,type(v).__name__, (len(v) if hasattr(v,'__len__') else ''))
        s=json.dumps(v)[:600]; print(s)

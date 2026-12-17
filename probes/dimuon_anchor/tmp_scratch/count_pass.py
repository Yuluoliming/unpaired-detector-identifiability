
import json, numpy as np, sys
sys.path.insert(0,'code')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
for region in d['regions']:
    s=d['regions'][region]['slices']
    u=[x for x in s if x.get('usable') and x['n_window']>=20000]
    print(region,'total',len(s),'usable',sum(1 for x in s if x.get('usable')),'pass(nwin>=20000)',len(u))
    if region=='jpsi':
        for x in sorted(u,key=lambda z:(z['apt'][0],z['abseta'][0])):
            print('   pT %5.1f-%5.1f eta %.1f-%.1f nwin %.0f'%(x['apt'][0],x['apt'][1],x['abseta'][0],x['abseta'][1],x['n_window']))

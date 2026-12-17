import json
from pathlib import Path
base=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json'))
arms={'lin':'v32_bglin','cub':'v32_bgcub'}
for name,dirn in arms.items():
    arm=json.load(open(f'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{dirn}/hist_validation.json'))
    flips=[]; maxdev=0; maxrow=None
    for reg in ('jpsi','psi2s','ups1s'):
        rb={(r['ieta'],r['ipt']):r for r in base['regions'][reg]['rows']}
        for r in arm['regions'][reg]['rows']:
            b=rb[(r['ieta'],r['ipt'])]
            if (abs(b['ratio']-1)<=0.1) != (abs(r['ratio']-1)<=0.1):
                flips.append((reg,r['ieta'],r['ipt'],round(b['ratio'],3),round(r['ratio'],3)))
            d=abs(r['ratio']-b['ratio'])
            if d>maxdev: maxdev=d; maxrow=(reg,r['ieta'],r['ipt'],round(b['ratio'],3),round(r['ratio'],3))
    print(name,'pass',arm['overall_primary']['n_pass'],'flips',len(flips),flips[:8],'max ratio change',round(maxdev,3),maxrow)

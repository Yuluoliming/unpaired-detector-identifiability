import json
m=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json',encoding='utf-8'))
for r in ['jpsi','psi2s','ups1s','z']:
    cells=m['regions'][r]['cells']
    k0=list(cells.keys())[0]
    print('==',r,'nominal keys',list(cells[k0]['nominal'].keys()))
    tp=ts=tw=0.0
    for lab,c in cells.items():
        nm=c['nominal']
        tp+=nm.get('n_peak',0); ts+=nm.get('n_sideband',0); tw+=nm.get('sum_weight',0)
    print('  peak',tp,'sb',ts,'sumw',round(tw,1))
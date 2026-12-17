import json
m=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json',encoding='utf-8'))
for r in ['jpsi','psi2s','ups1s','z']:
    cells=m['regions'][r]['cells']
    tp=ts=tw=tn=0.0
    for lab,c in cells.items():
        nm=c['nominal']
        tp+=nm.get('peak_pairs',0); ts+=nm.get('sideband_pairs',0); tw+=nm.get('sum_w',0); tn+=nm.get('n_pairs_stored',0)
    print(r,'peak',tp,'sb',ts,'stored',tn,'sumw',round(tw,1))
import json
m=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json',encoding='utf-8'))
for r in ['jpsi','psi2s','ups1s','z']:
    cells=m['regions'][r]['cells']
    print('==',r,'n_cells',len(cells))
    k0=list(cells.keys())[0]
    print('cell keys',list(cells[k0].keys())[:20])
    tot_peak=0; tot_sb=0; tot_w=0
    for lab,c in cells.items():
        if not isinstance(c,dict) or 'nominal' not in c:
            continue
        nm=c['nominal']
        tot_peak+=nm.get('n_peak',0); tot_sb+=nm.get('n_sideband',0); tot_w+=nm.get('sum_weight',0)
    print('nominal peak',tot_peak,'sb',tot_sb,'sumw',round(tot_w,1))
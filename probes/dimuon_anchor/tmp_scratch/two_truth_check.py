import json,numpy as np
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json',encoding='utf-8'))
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_prior/hist_validation.json',encoding='utf-8'))
rows=[]
for reg in ['jpsi','psi2s','ups1s']:
    ra={ (r['ieta'],r['ipt']):r for r in a['regions'][reg]['rows']}
    rb={ (r['ieta'],r['ipt']):r for r in b['regions'][reg]['rows']}
    for k in ra:
        if k in rb:
            x=ra[k]['sigma_sim_MeV']/rb[k]['sigma_sim_MeV']-1
            rows.append((reg,k,ra[k]['sigma_sim_MeV'],rb[k]['sigma_sim_MeV'],x))
vals=np.array([abs(r[4]) for r in rows])
print('n',len(vals),'median abs',np.median(vals),'max',vals.max(),'p90',np.percentile(vals,90))
print('median signed',np.median([r[4] for r in rows]))
for r in rows: print(r[0],r[1],round(r[2],2),round(r[3],2),round(100*r[4],2))

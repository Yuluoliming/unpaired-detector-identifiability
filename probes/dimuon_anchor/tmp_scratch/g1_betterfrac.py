import json, numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/protocol_matched_benchmark.json'))
ser=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
net={(r['region'],r['ieta'],r['ipt']):r for r in ser['rows']}
BAND=0.10
for tag,key in (('soft','soft_fit'),('hist','hist_fit')):
    rows=d[tag]['representative_cells']
    fam={(r['region'],r['ieta'],r['ipt']):r[key] for r in rows}
    common=[k for k in fam if k in net]
    fl=np.abs(np.log(np.array([fam[k] for k in common])))
    nkey='ratio_soft_fit' if key=='soft_fit' else 'ratio_fit_fit'
    nl=np.abs(np.log(np.array([net[k][nkey] for k in common])))
    dm=fl**2-nl**2
    rng=np.random.default_rng(20261106)
    frac=[]
    dp=[]
    for _ in range(4000):
        idx=rng.integers(0,len(common),len(common))
        frac.append(np.mean(dm[idx]>0))
        dp.append(np.mean((np.abs(np.array([fam[common[i]] for i in idx])-1)<=BAND).astype(float)-(np.abs(np.array([net[common[i]][nkey] for i in idx])-1)<=BAND).astype(float)))
    print(tag,'cells',len(common),'net_better_frac_median',np.median(frac),'mean',np.mean(frac),'pass_med',np.median(dp))

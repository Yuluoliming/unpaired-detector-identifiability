import json, numpy as np
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
for key in ['ratio_fit_fit','ratio_soft_fit']:
    for mode in ['absdiff','abslog']:
        n=0
        for r in s['rows']:
            v=r[key]
            ok=(abs(v-1)<=0.10) if mode=='absdiff' else (abs(np.log(v))<=0.10)
            n+=ok
        print(key,mode,n)
h=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json'))
for key in ['ratio']:
    for mode in ['absdiff','abslog']:
        n=0
        for reg in ['jpsi','psi2s','ups1s']:
            for r in h['regions'][reg]['rows']:
                v=r[key]
                ok=(abs(v-1)<=0.10) if mode=='absdiff' else (abs(np.log(v))<=0.10)
                n+=ok
        print('hist',key,mode,n)

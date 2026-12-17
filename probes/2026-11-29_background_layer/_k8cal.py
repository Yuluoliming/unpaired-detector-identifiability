
import json, numpy as np
d = json.load(open('bg_joint_K8.json'))
for res in ('Z','J'):
    for mode in ('B','A'):
        raw = d[res + '_raw'][mode]
        for p in ('a','s'):
            v = np.array(raw[p], float); sv = np.array(raw['sig_' + p], float)
            print('%s %s %s  n=%d  sd=%.4e  med_sig=%.4e  mean_sig=%.4e  ratio=%.3f  pullw=%.3f'
                  % (res, mode, p, len(v), v.std(ddof=1), np.median(sv), sv.mean(),
                     v.std(ddof=1)/np.median(sv), v.std(ddof=1)/sv.mean()))
        chi = np.array(raw['chi2'], float)
        print('   chi2/ndf mean %.3f  ndf %d' % (chi.mean()/raw['ndf'], raw['ndf']))

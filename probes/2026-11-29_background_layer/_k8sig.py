# -*- coding: utf-8 -*-
import json, numpy as np
d = json.load(open('bg_joint_K8.json', encoding='utf-8'))
for res in ('Z', 'J'):
    for mode in ('A', 'B'):
        r = d[res + '_raw'][mode]
        print(res, mode, 'median sig_a %.3e  median sig_s %.3e  sd_s %.3e  sd_a %.3e  chi2/ndf %.3f'
              % (np.median(r['sig_a']), np.median(r['sig_s']), np.std(r['s'], ddof=1), np.std(r['a'], ddof=1),
                 np.sum(r['chi2']) / (r['ndf'] * len(r['s']))))
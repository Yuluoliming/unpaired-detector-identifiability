import json,sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected_partial.json',encoding='utf-8'))
b=d['regions']['z']
for lab,c in b['cells'].items():
    print(lab,'usable',c.get('usable'),'pred_sum %.0f yield %.0f'%(c.get('pred_sum',0),c.get('data_yield_counts',0)),'data mu %.1f sig %.1f'%(c['data']['mu']*1000,c['data']['sigma']*1000))
    for t in ('bkg','nobkg','nofsr'):
        if t in c and 'mu' in c[t]:
            r=c[t]; print('   ',t,'mu %.1f sig %.1f chi2 %.1f conv %s bound %s'%(r['mu']*1000,r['sigma']*1000,r['chi2_ndf'],r['converged'],r['at_bound']))
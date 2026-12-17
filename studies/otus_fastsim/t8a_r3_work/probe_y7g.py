
import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y7_uncorrected.json',encoding='utf-8'))
for k,v in d['resonances'].items():
    print('==',k)
    for lab in v['labels']:
        c=v['per_cell'][lab]
        m=c['M0']
        print('  %-6s rel_mu=%+0.4f rel_sig=%+0.4f chi2=%.1f predmu=%.5f datasig=%.5f predsig=%.5f'%(lab,m['rel_mu_pct'],m['rel_sigma_pct'],m['pred_fit']['chi2_ndf'],m['pred_mu'],m['data_sigma'],m['pred_sigma']))

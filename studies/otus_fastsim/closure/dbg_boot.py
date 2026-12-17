import json,sys
sys.stdout.reconfigure(encoding='utf-8')
import glob
for f in ['V7_closure_jpsi.json','V7_closure_psi2s.json','V7_closure_ups1s.json','V7_closure_ups1s_nos100.json','V7_closure_ups1s_nos200.json','V7_closure_ups1s_ebkg.json']:
    d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/'+f,encoding='utf-8'))
    for k,v in d['cases'].items():
        b=v.get('bootstrap') or {}
        print(k,'boot n_ok',b.get('n_ok'),'mu %.4f±%.4f q16 %.4f q84 %.4f'%(b.get('rel_mu_pct_mean',0),b.get('rel_mu_pct_err',0),b.get('rel_mu_q16',0),b.get('rel_mu_q84',0)),'sig %.4f±%.4f q16 %.4f q84 %.4f'%(b.get('rel_sigma_pct_mean',0),b.get('rel_sigma_pct_err',0),b.get('rel_sigma_q16',0),b.get('rel_sigma_q84',0)))
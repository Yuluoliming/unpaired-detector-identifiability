
import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y7_uncorrected.json',encoding='utf-8'))
for k,v in d['resonances'].items():
    print('==',k,'n_os',v['n_os'],'window',v['fit_window'],'bin',v['bin_width'])
    for est in ('M0','M1','M2'):
        m=v['merged'].get(est,{})
        print('  ',est,'keys',list(m.keys()))
        print('    ',json.dumps({kk:m[kk] for kk in m if kk in ('rel_mu_pct','rel_sigma_pct','pred_mu','pred_sigma','data_mu','data_sigma','rel_mu_err_pct','rel_sigma_err_pct','note','estimator','n_used_cells')},ensure_ascii=False)[:400])


import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y7_uncorrected.json',encoding='utf-8'))
for k,v in d['resonances'].items():
    print('==',k,'n_os',v['n_os'],'window',v['fit_window'],'bin',v['bin_width'],'subsample',v.get('subsample'),'n_cells',v['merged'].get('n_cells'))
    for est in ('M0','M1','M2'):
        m=v['merged'].get(est,{})
        if not m: print('  ',est,'MISSING'); continue
        print('  %s pred_mu=%.6f pred_sig=%.6f data_mu=%.6f data_sig=%.6f rel_mu=%+.4f rel_sig=%+.4f err_mu=%.4f err_sig=%.4f chi2ndf=%.3f conv=%s'%(
          est,m['pred_mu'],m['pred_sigma'],m['data_mu'],m['data_sigma'],m['rel_mu_pct'],m['rel_sigma_pct'],m['rel_mu_err_pct'],m['rel_sigma_err_pct'],m['pred_fit']['chi2_ndf'],m['pred_fit']['converged']))
    s=v['summary']
    print('   summary:',json.dumps(s,ensure_ascii=False)[:600])

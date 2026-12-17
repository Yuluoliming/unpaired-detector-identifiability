import json,sys,math
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json',encoding='utf-8'))
for r in ('jpsi','psi2s','ups','z'):
    b=d['resonances'][r]; s=b['sensitivity']
    print("###",r,"window",b['fit_window'],"binw",b['bin_width'])
    for est in ('M0','M1','M2'):
        x=s[est]
        f=lambda v: ("nan" if v is None or (isinstance(v,float) and math.isnan(v)) else ("%.6g"%v))
        print("  %-3s sig_s-0.1=%s sig_s0=%s sig_s+0.1=%s sig_res105=%s | S_FSR=%s+-%s S_res=%s+-%s ratio=%s | worth=%s stat_ratio=%s"%(
          est,f(x.get('sigma_s-0.1')),f(x.get('sigma_s0')),f(x.get('sigma_s+0.1')),f(x.get('sigma_res105')),
          f(x.get('S_FSR')),f(x.get('S_FSR_err')),f(x.get('S_res')),f(x.get('S_res_err')),f(x.get('ratio')),
          x.get('worth_considering_as_nominal'),f(x.get('data_stat_ratio_to_M0'))))
    mf=b['merged_fits']
    print("  merged keys:",list(mf.keys()))
    for k,v in mf.items():
        if isinstance(v,dict):
            print("   ",k,{kk:(round(vv,6) if isinstance(vv,float) else vv) for kk,vv in v.items() if kk in ('ok','mu','sigma','chi2_ndf','converged','sigma0_best','n_entries')})
    print("  data_stat keys:",list(b['data_stat'].keys()))
    print("  data_stat merged:",json.dumps(b['data_stat'].get('merged'),ensure_ascii=False)[:500])

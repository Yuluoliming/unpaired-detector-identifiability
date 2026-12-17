import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json',encoding='utf-8'))
for r in ('jpsi','psi2s','ups','z'):
    b=d['resonances'][r]
    print("="*70); print(r,"labels",len(b['labels']),"window",b['fit_window'],"binw",b['bin_width'],"wall",round(b['wall_s'],1))
    print(" merged_fits keys",list(b['merged_fits'].keys()))
    for est in ('M0','M1','M2'):
        f=b['merged_fits'].get(est)
        if not isinstance(f,dict): print("  ",est,f); continue
        print("  ",est,{k:(round(v,6) if isinstance(v,float) else v) for k,v in f.items() if k in ('mu','sigma','mu_GeV','sigma_GeV','chi2_ndf','converged','at_bound','n_bins','sigma_pct_of_M0')})
    print(" sensitivity:",json.dumps(b['sensitivity'],ensure_ascii=False)[:1200])
    print(" data_stat:",json.dumps(b['data_stat'],ensure_ascii=False)[:800])
    print(" y4_closure:",json.dumps(b['y4_closure'],ensure_ascii=False)[:400])
print("="*70)
print("y4_closure top:",json.dumps(d['y4_closure'],ensure_ascii=False)[:600])
print("settings estimators:",json.dumps(d['settings']['estimators'],ensure_ascii=False))
print("s_values",d['settings']['s_values'],"res_scale",d['settings']['res_scale'])

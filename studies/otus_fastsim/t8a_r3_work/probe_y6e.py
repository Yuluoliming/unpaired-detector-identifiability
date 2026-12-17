import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json',encoding='utf-8'))
for r in ('jpsi','psi2s','ups','z'):
    b=d['resonances'][r]
    print("###",r)
    for k,v in b['merged_fits'].items():
        print("  ",k,json.dumps(v,ensure_ascii=False)[:600])
    print("  n_cells per est:",{e:b['data_stat']['merged'][e].get('n_cells') for e in ('M0','M1','M2')})
    print("  per_cell count:",len(b['per_cell_fits']))

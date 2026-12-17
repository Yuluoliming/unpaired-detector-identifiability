import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json',encoding='utf-8'))
for v in ['bootstrap_only','both']:
    x=d['sensitivity'].get(v) or d['variants'].get(v)
    print('=====',v,x['definition'][:160])
    print(' n_meas',x['n_measured'],'ge3',x['n_abs_pull_ge_3'],'by_state',json.dumps(x['n_by_state']))
    w=x['by_scope']['all_states'].get('worst',[])[:6]
    print(' worst',[(e['state'],e['side'],e['cell'],e['model'],e['quantity'],round(e['pull'],2)) for e in w])
import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json',encoding='utf-8'))
for v in ['original','filter_only','both']:
    x=d['variants'][v]; print(v,'n_meas',x['n_measured'],'ge3',x['n_abs_pull_ge_3'],'bystate',json.dumps(x['n_by_state']))
print('scope both',json.dumps(d['headline']['requested_three_conventions']['both'],ensure_ascii=False)[:900])
print('survival',json.dumps(d['original_22_survival'],ensure_ascii=False)[:1500])
print('bootstrap',json.dumps({k:v for k,v in d['bootstrap'].items() if k!='cells'},ensure_ascii=False)[:1200])
print('notes',json.dumps(d['notes'],ensure_ascii=False)[:1500])
print('runtime',d['runtime_s'])
print('common',json.dumps({k:v for k,v in d['common_measured_set'].items() if not isinstance(v,list)},ensure_ascii=False)[:800])
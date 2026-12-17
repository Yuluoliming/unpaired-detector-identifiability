import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json',encoding='utf-8'))
print(json.dumps(d['settings'],ensure_ascii=False,indent=1))
print("data_stat rule:",json.dumps(d['resonances']['jpsi']['data_stat'].get('rule'),ensure_ascii=False))
print("per_cell_sensitivity jpsi M0 sample:",json.dumps(list(d['resonances']['jpsi']['per_cell_sensitivity'].items())[:2],ensure_ascii=False)[:800])
print("z y4_closure:",json.dumps(d['resonances']['z']['y4_closure'],ensure_ascii=False))
print("started/finished:",d['started_at_local'],d['finished_at_local'],"peakmb",d['peak_working_set_mb'])

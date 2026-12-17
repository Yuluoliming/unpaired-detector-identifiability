import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json'))
print('status',d.get('status'),'wall',d.get('wall_s'),'updated',d.get('finished_at_local') or d.get('updated_at_local'))
st=d['steps']
print('n steps',len(st),'order',len(d['step_order']))
for s in ['Z4_s-0.25','Z4_s-0.1','Z4_s+0.1','Z4_oldkernel']:
    e=st.get(s)
    print(s, 'present' if e else 'MISSING', json.dumps((e or {}).get('fit_0p02',{}),ensure_ascii=False)[:200] if e else '')
print('s_scan:',json.dumps(d.get('s_scan'),ensure_ascii=False)[:1500])
print('boot:',json.dumps({k:(v if not isinstance(v,dict) else list(v.keys())) for k,v in (d.get('bootstrap') or {}).items()},ensure_ascii=False)[:600])
print('stop_conditions:',json.dumps(d.get('stop_conditions'),ensure_ascii=False)[:400])

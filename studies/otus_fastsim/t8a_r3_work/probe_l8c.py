import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/L8_fsroff_world.json',encoding='utf-8'))
print("keys",list(d.keys()))
print("states",list(d['states'].keys()))
for st,b in d['states'].items():
    arms=b.get('arms',{})
    print("="*50,st,"drop",b.get('drop_cells'),"cells",len(b.get('cells_used',[])))
    for a,v in arms.items():
        m=v.get('merged',{})
        print("  ",a,"O.ok",m.get('O',{}).get('ok'),"E.ok",m.get('E',{}).get('ok'),"rel_mu",m.get('rel_mu_pct'),"rel_sigma",m.get('rel_sigma_pct'),"boot",json.dumps(v.get('bootstrap'),ensure_ascii=False)[:200])
    print("   difference:",json.dumps(b.get('difference'),ensure_ascii=False)[:500])
    print("   wall",b.get('wall_s'))
print("top-level keys of interest:",{k:d[k] for k in d if k in ('approximation','deviations','wall_s')})
d2=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json',encoding='utf-8'))
print("Y6 finished",d2.get('finished_at_local'))
for r,b in d2['resonances'].items():
    print(r,{k:v for k,v in b.items() if k in ('s_fsr_source','finalize_hint','y4_closure')})
print("Y6 top extra keys:",[k for k in d2 if k not in ('task','driver','status','started_at_local','settings','resonances','inputs_sha256','y4_closure','wall_s','peak_working_set_mb','finished_at_local')])

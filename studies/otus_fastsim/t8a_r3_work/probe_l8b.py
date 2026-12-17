import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/L8_fsroff_world.json',encoding='utf-8'))
for st,b in d['states'].items():
    print("="*60,st)
    for k,v in b.items():
        if k in ('sigma_by_cell',): continue
        s=json.dumps(v,ensure_ascii=False)
        print(" ",k,":",s[:700])

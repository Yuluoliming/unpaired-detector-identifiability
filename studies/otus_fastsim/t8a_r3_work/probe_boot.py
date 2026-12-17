
import json,sys,os
sys.stdout.reconfigure(encoding='utf-8')
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_psi2s_nominal.json'
d=json.load(open(p,encoding='utf-8'))
print('mtime',os.path.getmtime(p))
print('keys',[k for k in d.keys()])
b=d.get('bootstrap')
print('bootstrap type',type(b).__name__,'n',len(b) if b else 0)
if b:
    for k in list(b)[:3]:
        print(k, json.dumps(b[k],ensure_ascii=False)[:300])
print('bootstrap_meta',json.dumps(d.get('bootstrap_meta'),ensure_ascii=False)[:400])

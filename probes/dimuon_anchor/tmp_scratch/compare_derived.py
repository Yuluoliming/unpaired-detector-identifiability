import json,hashlib
from pathlib import Path
for name in ['checkpoint_arch_v26.json','closure_split_v26.json']:
    p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers')/name; b=p.with_suffix('.v1.json')
    a=json.loads(b.read_text()); c=json.loads(p.read_text())
    print(name,'sha old',hashlib.sha256(b.read_bytes()).hexdigest()[:16],'new',hashlib.sha256(p.read_bytes()).hexdigest()[:16],'equal_bytes',b.read_bytes()==p.read_bytes(),'equal_obj',a==c)
    if a!=c:
        def walk(x,y,path=''):
            if type(x)!=type(y): print('TYPE',path,type(x),type(y)); return
            if isinstance(x,dict):
                for k in sorted(set(x)|set(y)):
                    if k not in x: print('ONLY_NEW',path+'/'+str(k))
                    elif k not in y: print('ONLY_OLD',path+'/'+str(k))
                    else: walk(x[k],y[k],path+'/'+str(k))
            elif isinstance(x,list):
                if len(x)!=len(y): print('LEN',path,len(x),len(y))
                for i,(u,v) in enumerate(zip(x,y)): walk(u,v,path+'/'+str(i))
            elif x!=y: print('DIFF',path,repr(x),repr(y))
        walk(a,c)

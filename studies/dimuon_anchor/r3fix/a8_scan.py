
import json,glob,re
for f in glob.glob('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*.json')+glob.glob('results/*/*.json'):
    try: d=json.load(open(f))
    except Exception: continue
    s=json.dumps(d)
    if '"toy' in s.lower() or '19.6' in s or '0.196' in s:
        hits=[]
        def walk(x,path=''):
            if isinstance(x,dict):
                for k,v in x.items(): walk(v,path+'/'+str(k))
            elif isinstance(x,list):
                for i,v in enumerate(x): walk(v,path+'/%d'%i)
            else:
                if isinstance(x,(int,float)) and (abs(x-0.196)<0.0015 or abs(x-19.6)<0.06): hits.append((path,x))
        walk(d)
        if hits: print(f, hits[:8])

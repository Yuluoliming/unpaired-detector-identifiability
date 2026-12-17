
import json, glob, os
hits=[]
for f in glob.glob('results/**/*.json', recursive=True):
    try: d=json.load(open(f))
    except Exception: continue
    def walk(o,p=''):
        if isinstance(o,dict):
            for k,v in o.items(): walk(v,p+'/'+k)
        elif isinstance(o,list):
            for i,v in enumerate(o[:200]): walk(v,p+f'[{i}]')
        else:
            if isinstance(o,(int,float)):
                if ('fwhm' in p.lower() or 'width' in p.lower()):
                    if 1.12<abs(o)<1.16 or 80<abs(o)<84:
                        hits.append((f,p,o))
walk(d)
for h in hits[:40]: print(h)
print('total',len(hits))

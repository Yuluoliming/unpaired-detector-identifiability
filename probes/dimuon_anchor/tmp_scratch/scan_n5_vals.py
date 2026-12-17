import json,math
from pathlib import Path
def walk(x,p,f):
    if isinstance(x,dict):
        for k,v in x.items(): walk(v,p+'/'+str(k),f)
    elif isinstance(x,list):
        for i,v in enumerate(x): walk(v,p+f'/{i}',f)
    else:
        try:
            v=float(x)
        except Exception: return
        if abs(v-0.966)<0.0006 or abs(v-0.975)<0.0006:
            print(f,p,v)
for f in Path('results').rglob('*.json'):
    try: d=json.loads(f.read_text(encoding='utf-8'))
    except Exception: continue
    walk(d,'',str(f))

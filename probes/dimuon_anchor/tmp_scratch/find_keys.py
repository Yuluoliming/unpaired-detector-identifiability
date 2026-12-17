import json,sys
def walk(o,p=''):
 if isinstance(o,dict):
  for k,v in o.items():
   np=p+'.'+k if p else k
   if any(s in k.lower() for s in sys.argv[2:]): print(np,'=',repr(v)[:300])
   walk(v,np)
 elif isinstance(o,list):
  for i,v in enumerate(o[:3]): walk(v,p+f'[{i}]')
d=json.load(open(sys.argv[1]));walk(d)

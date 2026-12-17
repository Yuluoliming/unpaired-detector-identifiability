import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rebuild_verification_4vec.json'))
def walk(o,p=''):
 if isinstance(o,dict):
  for k,v in o.items(): walk(v,p+'.'+k if p else k)
 elif isinstance(o,list):
  print(p,'= list len',len(o),'first',repr(o[0])[:200])
 else: print(p,'=',repr(o)[:200])
walk(d)

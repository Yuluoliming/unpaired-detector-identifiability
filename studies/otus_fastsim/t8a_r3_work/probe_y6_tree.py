import json,sys
sys.stdout.reconfigure(encoding='utf-8')
def walk(o,pre='',depth=0):
    if depth>2: return
    if isinstance(o,dict):
        for k,v in o.items():
            t=type(v).__name__
            n=len(v) if isinstance(v,(dict,list)) else ''
            print(f"{pre}{k} <{t}{' '+str(n) if n!='' else ''}>")
            if isinstance(v,(dict,list)) and depth<2: walk(v,pre+'  ',depth+1)
    elif isinstance(o,list) and o:
        walk(o[0],pre+'  [0] ',depth+1)
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json',encoding='utf-8'))
print("TOP:",list(d.keys()))
print("status",d.get('status'),"wall",d.get('wall_s'))
walk(d)

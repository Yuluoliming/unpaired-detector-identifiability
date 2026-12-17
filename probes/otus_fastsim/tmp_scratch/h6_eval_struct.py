
import json
p=r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_b0_crossprocess.json'
d=json.load(open(p,encoding='utf-8'))
def walk(o,pre='',depth=0,maxd=2):
    if depth>maxd: return
    if isinstance(o,dict):
        for k,v in o.items():
            t=type(v).__name__
            if isinstance(v,(dict,list)):
                n=len(v)
                print(f"{pre}{k}: {t}({n})")
                walk(v,pre+'  ',depth+1,maxd)
            else:
                s=repr(v)
                if len(s)>80: s=s[:77]+'...'
                print(f"{pre}{k}: {t} {s}")
    elif isinstance(o,list):
        if o and isinstance(o[0],(dict,list)):
            print(f"{pre}[0] sample: {type(o[0]).__name__}")
            walk(o[0],pre+'  ',depth+1,maxd)
        else:
            print(f"{pre}list head {o[:6]}")
walk(d)

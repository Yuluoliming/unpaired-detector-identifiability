
import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.v1.json'))
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
def walk(x,y,p=''):
    out=[]
    if type(x)!=type(y): return [(p,'type')]
    if isinstance(x,dict):
        for k in set(x)|set(y):
            if k not in x: out.append((p+'/'+k,'new'))
            elif k not in y: out.append((p+'/'+k,'gone'))
            else: out+=walk(x[k],y[k],p+'/'+k)
    elif isinstance(x,list):
        if len(x)!=len(y): out.append((p,'len'))
        else:
            for i,(u,v) in enumerate(zip(x,y)): out+=walk(u,v,p+'[%d]'%i)
    else:
        if isinstance(x,float):
            if abs(x-y)>1e-12*max(1,abs(x)): out.append((p,'val'))
        elif x!=y: out.append((p,'val'))
    return out
from collections import Counter
print(Counter(t for _,t in walk(a,b)))

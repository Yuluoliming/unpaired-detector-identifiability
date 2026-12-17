
import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.v1.json'))
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
def walk(x,y,p=''):
    out=[]
    if type(x)!=type(y): return [(p,'type',x,y)]
    if isinstance(x,dict):
        for k in set(x)|set(y):
            if k not in x or k not in y: continue
            out+=walk(x[k],y[k],p+'/'+k)
    elif isinstance(x,list):
        for i,(u,v) in enumerate(zip(x,y)): out+=walk(u,v,p+'[%d]'%i)
    else:
        if isinstance(x,float):
            if abs(x-y)>1e-12*max(1,abs(x)): out.append((p,'val',x,y))
        elif x!=y: out.append((p,'val',x,y))
    return out
for t in walk(a,b): print(t)

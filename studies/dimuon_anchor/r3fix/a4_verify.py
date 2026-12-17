
import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.v2.json'))
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
def walk(x,y,p=''):
    out=[]
    if type(x)!=type(y): return [(p,'type',x,y)]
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
            if abs(x-y)>1e-12*max(1,abs(x)): out.append((p,'val',x,y))
        elif x!=y: out.append((p,'val',x,y))
    return out
from collections import Counter
d=walk(a,b)
print(Counter(t for _,t,*_ in d))
for t in d:
    if t[1]=='val': print(t)
print('n cells with new keys:', sum(1 for c in b['cells'] if 'J_fitted' in c))
print('cell0:', {k:b['cells'][0][k] for k in ('G_a0_fitted','w_fitted_MeV','J_fitted','w_analytic_MeV')})

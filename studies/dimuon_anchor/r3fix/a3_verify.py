
import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.v1.json'))
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
def walk(x,y,p=''):
    out=[]
    if type(x)!=type(y): out.append((p,'type',type(x).__name__,type(y).__name__)); return out
    if isinstance(x,dict):
        for k in set(x)|set(y):
            if k not in x: out.append((p+'/'+k,'new',None,y[k]))
            elif k not in y: out.append((p+'/'+k,'gone',x[k],None))
            else: out+=walk(x[k],y[k],p+'/'+k)
    elif isinstance(x,list):
        if len(x)!=len(y): out.append((p,'len',len(x),len(y)))
        else:
            for i,(u,v) in enumerate(zip(x,y)): out+=walk(u,v,p+'[%d]'%i)
    else:
        if isinstance(x,float):
            if abs(x-y)>1e-12*max(1,abs(x)): out.append((p,'val',x,y))
        elif x!=y: out.append((p,'val',x,y))
    return out
d=walk(a,b)
print('diffs:',len(d))
for t in d[:12]: print(t)
print('cond keys:', sorted(k for k in b['fisher']['num_npz']['flat_0.01'].keys()))

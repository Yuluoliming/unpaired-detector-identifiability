import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.v1.json'))
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json'))
def walk(x,y,p=''):
    if type(x)!=type(y):
        print('TYPE',p,type(x),type(y)); return
    if isinstance(x,dict):
        for k in sorted(set(x)|set(y)):
            if k not in x: print('ADDED',p+'/'+k,repr(y[k])[:100])
            elif k not in y: print('REMOVED',p+'/'+k,repr(x[k])[:100])
            else: walk(x[k],y[k],p+'/'+k)
    elif isinstance(x,list):
        if len(x)!=len(y): print('LEN',p,len(x),len(y)); return
        for i,(u,v) in enumerate(zip(x,y)): walk(u,v,p+'/'+str(i))
    else:
        if x!=y: print('DIFF',p,repr(x),'->',repr(y))
walk(a,b)

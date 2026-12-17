import numpy as np, json
z=np.load('D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz')
def wq(x,w,q):
    o=np.argsort(x); x=x[o]; w=w[o]; c=np.cumsum(w); c/=c[-1]
    return float(np.interp(q,c,x))
out={}
for st,key in [('jpsi','443'),('psi2s','100443'),('ups1s','553'),('z','23')]:
    xs=[];ws=[]; bins={}
    b=0
    while True:
        k='%s__onia_bin%d_x1'%(key,b)
        if k not in z: break
        x1=z['%s__onia_bin%d_x1'%(key,b)].astype(float); w=z['%s__onia_bin%d_weight'%(key,b)].astype(float)
        x2=z['%s__onia_bin%d_x2'%(key,b)].astype(float)
        x=np.concatenate([x1,x2]); ww=np.concatenate([w,w])
        bins['bin%d'%b]={'n':int(w.size),'n_eff':float(w.sum()**2/(w*w).sum()),'q05':wq(x,ww,0.05),'mean_1mx':float(np.average(1-x,weights=ww))}
        xs.append(x);ws.append(ww); b+=1
    x=np.concatenate(xs);w=np.concatenate(ws)
    out[st]={'n_entries':int(w.size//2),'q05':wq(x,w,0.05),'mean_1mx':float(np.average(1-x,weights=w)),'bins':bins}
print(json.dumps(out,indent=1))
json.dump(out,open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/kernel_x_quantiles.json','w'),indent=1)
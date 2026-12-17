import sys,json,numpy as np
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/width_estimators')
import common as C

def rebin(h,n):
    m=(len(h)//n)*n
    return h[:m].reshape(-1,n).sum(axis=1)

def stats(h,c,label):
    k=int(np.argmax(h)); print(label,'peak',c[k],h[k])

m=C.load_single_shard_window()
print('single n',m.size)
for nb in (150,300,600,1200):
    lo,hi=C.M0-0.15,C.M0+0.15
    h,e,c=C.hist1d(m,lo,hi,nb)
    raw=C.fwhm(h,c)*1000
    side=np.abs(c-C.M0)>0.06
    coeff=np.polyfit(c[side],h[side],2); bg=np.polyval(coeff,c)
    sub=C.fwhm(h-bg,c)*1000
    print('single bin',150*2/nb,'MeV raw',raw,'sub2',sub)
# full
h,edges,c=C.load_anchor()
hf=h.sum(axis=(1,2)).astype(float)
sel=(c>=C.M0-0.15)&(c<=C.M0+0.15)
for nb in (300,600,1200):
    # rebin hf in window from 0.5 MeV
    hw=hf[sel]; cw=c[sel]
    n=(len(hw)//(nb//300))* (nb//300) if nb%300==0 else None
    if nb==300: hh,c2=hw,cw
    else:
        f=nb//300; hh=rebin(hw,f); c2=cw[:len(hh)*f].reshape(-1,f).mean(axis=1)
    raw=C.fwhm(hh,c2)*1000
    side=np.abs(c2-C.M0)>0.06
    coeff=np.polyfit(c2[side],hh[side],2); sub=C.fwhm(hh-np.polyval(coeff,c2),c2)*1000
    print('full bin',150*2/nb,'raw',raw,'sub2',sub)
# W2/W3 shapes at 0.5 and 1
for name,path in [('w2','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w2_cellwise_shapes.npz'),('w3','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w3_cellwise_estimatorA.npz')]:
    z=np.load(path); cc=z['centers']
    for k in z.files:
        if k=='centers': continue
        hh=z[k][:len(cc)]
        if k.startswith('sub_') or k in ('raw12','residual_sum'):
            print(name,k,'0.5',C.fwhm(hh,cc)*1000)
            f=2; h2=rebin(hh,f); c2=cc[:len(h2)*f].reshape(-1,f).mean(axis=1)
            print(name,k,'1.0',C.fwhm(h2,c2)*1000)

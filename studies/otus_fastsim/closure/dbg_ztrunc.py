import sys,numpy as np,glob
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/src')
files=sorted(glob.glob('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz'))[:3]
pt1=[];pt2=[];eta1=[];eta2=[];m=[]
for f in files:
    d=np.load(f); pt1.append(d['pt1']);pt2.append(d['pt2']);eta1.append(d['eta1']);eta2.append(d['eta2']);m.append(d['m'])
pt1=np.concatenate(pt1);pt2=np.concatenate(pt2);eta1=np.concatenate(eta1);eta2=np.concatenate(eta2);m=np.concatenate(m)
ab=0.5*(np.abs(eta1)+np.abs(eta2)); pb=0.5*(pt1+pt2)
for lo,hi in ((80,88),(88,92),(92,96),(96,110)):
    sel=(ab<0.6)&(m>=lo)&(m<hi)
    n=int(sel.sum())
    if n==0: print(lo,hi,'n=0'); continue
    q=np.percentile(pb[sel],[1,5,50,95,99])
    print('%d-%d GeV: n=%d pbarT q01/05/50/95/99 = %s frac(pbarT>=40)=%.3f'%(lo,hi,n,np.round(q,2),float((pb[sel]>=40).mean())))
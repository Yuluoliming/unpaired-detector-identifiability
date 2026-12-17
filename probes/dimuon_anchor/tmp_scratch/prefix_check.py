
import sys, numpy as np, glob
sys.path.insert(0,'code')
from otus_core import RESONANCES
M0=RESONANCES['jpsi'].mass
DS='D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1'
edges=np.linspace(M0-0.15,M0+0.15,3001); c=0.5*(edges[1:]+edges[:-1])
def fwhm(h):
    h=np.clip(h,0,None); k=int(np.argmax(h)); half=0.5*h[k]
    l=np.where(h[:k+1]<half)[0]; r=np.where(h[k:]<half)[0]
    if not len(l) or not len(r): return float('nan')
    i=l[-1]; j=k+r[0]
    def cross(i0,i1):
        y0,y1=h[i0]-half,h[i1]-half
        return c[i0] if y1==y0 else c[i0]+(c[i1]-c[i0])*(-y0)/(y1-y0)
    return abs(cross(i,i+1)-cross(j-1,j))*1000
Hp=np.zeros(len(c)); Hf=np.zeros(len(c))
npre=0; tot=0; ptp=[]; ptf=[]; etp=[]; etf=[]
done_pre=False
for sh in sorted(glob.glob(DS+'/part-*.npz')):
    z=np.load(sh)
    m=z['m']; sel=(m>=M0-0.15)&(m<=M0+0.15)
    mm=m[sel]; n=int(sel.sum())
    Hs,_=np.histogram(mm,bins=edges); Hf+=Hs; tot+=n
    pt=z['pt'][sel]; yy=np.abs(z['y'][sel])
    ptf.append(pt); etf.append(yy)
    if not done_pre:
        Hp+=Hs; npre+=n; ptp.append(pt); etp.append(yy)
        if npre>=200_000: done_pre=True
    del z, m, sel
PTf=np.concatenate(ptf); ETf=np.concatenate(etf)
PTp=np.concatenate(ptp); ETp=np.concatenate(etp)
print('prefix n=%d  FWHM=%.2f MeV  median pT=%.2f  median|y|=%.2f' % (npre, fwhm(Hp), np.median(PTp), np.median(ETp)))
print('full   n=%d  FWHM=%.2f MeV  median pT=%.2f  median|y|=%.2f' % (tot, fwhm(Hf), np.median(PTf), np.median(ETf)))
for lo,hi in [(0,5),(5,8),(8,15),(15,40),(40,200)]:
    fp=((PTp>=lo)&(PTp<hi)).mean(); ff=((PTf>=lo)&(PTf<hi)).mean()
    print('  pT %6.1f-%6.1f  prefix %.3f  full %.3f' % (lo,hi,fp,ff))


import sys, numpy as np, glob, json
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
print('shard      n      FWHM   peakMass  maxbin   medPT')
for sh in sorted(glob.glob(DS+'/part-*.npz')):
    z=np.load(sh); m=z['m']; sel=(m>=M0-0.15)&(m<=M0+0.15); mm=m[sel]
    pt=z['pt'][sel]
    h,_=np.histogram(mm,bins=edges)
    k=int(np.argmax(h))
    print('%s %8d %8.2f %9.4f %7d %7.2f' % (sh.split('part-')[1][:4], len(mm), fwhm(h), c[k], h[k], np.median(pt)))
    del z,m,sel
man=json.load(open(DS+'/manifest.json'))
print(json.dumps(man)[:1200])

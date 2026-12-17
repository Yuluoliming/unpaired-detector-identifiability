
import sys, numpy as np, glob
sys.path.insert(0,'code')
from otus_core import RESONANCES
M0=RESONANCES['jpsi'].mass
edges=np.linspace(M0-0.15,M0+0.15,301); c=0.5*(edges[1:]+edges[:-1])
H=np.zeros(300)
for sh in sorted(glob.glob('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz')):
    z=np.load(sh); m=z['m']; sel=(m>=M0-0.15)&(m<=M0+0.15)
    H+=np.histogram(m[sel],bins=edges)[0]; del z,m,sel
def fwhm(h):
    h=np.clip(h,0,None); k=int(np.argmax(h)); half=0.5*h[k]
    l=np.where(h[:k+1]<half)[0]; r=np.where(h[k:]<half)[0]
    if not len(l) or not len(r): return float('nan')
    i=l[-1]; j=k+r[0]
    def cr(i0,i1):
        y0,y1=h[i0]-half,h[i1]-half
        return c[i0] if y1==y0 else c[i0]+(c[i1]-c[i0])*(-y0)/(y1-y0)
    return abs(cr(i,i+1)-cr(j-1,j))*1000
side=np.abs(c-M0)>0.06
print('full n=%d  raw FWHM %.2f' % (H.sum(), fwhm(H)))
for order in (1,2,3):
    bg=np.polyval(np.polyfit(c[side],H[side],order),c)
    print('   order',order,'bgsub FWHM %.2f'%fwhm(np.clip(H-bg,0,None)))

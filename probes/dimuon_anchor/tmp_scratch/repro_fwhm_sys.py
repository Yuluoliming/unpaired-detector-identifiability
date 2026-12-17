
import sys, numpy as np, json
sys.path.insert(0,'code')
from otus_core import RESONANCES
M0=RESONANCES['jpsi'].mass
MU=0.1056583755
z=np.load('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-0000.npz')
m=z['m']; sel=(m>=M0-0.15)&(m<=M0+0.15)
def build(pt,eta,phi):
    return dict(px=pt*np.cos(phi),py=pt*np.sin(phi),pz=pt*np.sinh(eta))
def mass(a,b):
    e=(np.sqrt(a['px']**2+a['py']**2+a['pz']**2+MU**2)+np.sqrt(b['px']**2+b['py']**2+b['pz']**2+MU**2))
    return np.sqrt(np.clip(e**2-(a['px']+b['px'])**2-(a['py']+b['py'])**2-(a['pz']+b['pz'])**2,1e-9,None))
d={k:z[k][sel].astype(float) for k in ('pt1','eta1','phi1','pt2','eta2','phi2')}
m2=mass(build(d['pt1'],d['eta1'],d['phi1']),build(d['pt2'],d['eta2'],d['phi2']))
print('n',sel.sum(),'stored m mean',m[sel].mean(),'recomputed mean',m2.mean(),'max|diff|',np.abs(m[sel]-m2).max()*1000,'MeV')
edges=np.linspace(M0-0.15,M0+0.15,301); c=0.5*(edges[1:]+edges[:-1])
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
for name,x in (('stored',m[sel]),('recomp',m2)):
    hd,_=np.histogram(x,bins=edges)
    print(name,'raw FWHM %.2f'%fwhm(hd))
    for order in (1,2,3):
        bg=np.polyval(np.polyfit(c[side],hd[side],order),c)
        print('   order',order,'bgsub FWHM %.2f'%fwhm(np.clip(hd-bg,0,None)))

import json, numpy as np
from pathlib import Path
ROOT=Path('.')
summ=json.loads((ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json').read_text())
hz=np.load(ROOT/'D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz')
ETA=np.array([0.0,0.6,1.2,1.8,2.4]); PT=np.array([3.5,5.0,8.0,15.0,40.0,200.0])
C=(0.5,1.0,1.5,2.0,3.0,5.0,8.0)
def binf(v,e,n): return int(np.clip(np.searchsorted(e,v,side='right')-1,0,n-1))
for region in ('jpsi','psi2s','ups1s'):
    h=hz['h_'+region]; edges=hz['m_edges_'+region]; c=0.5*(edges[:-1]+edges[1:])
    print('\n',region,'hist',h.shape,'range',edges[0],edges[-1],'binw',(edges[-1]-edges[0])/(len(edges)-1))
    n_ok=0; n_usable=0; n_pass_old=0; n_pass_quad=0
    for s in summ['regions'][region]['slices']:
        if not s.get('usable'): continue
        n_usable+=1
        f=s.get('fit') or {}
        if 'sigma' not in f: continue
        sigma=float(f['sigma']); mu=float(f['mu'])
        ie=binf(0.5*(s['abseta'][0]+s['abseta'][1]),ETA,4); ip=binf(0.5*(s['apt'][0]+s['apt'][1]),PT,5)
        cnt=h[:,ie,ip].astype(float)
        # old median-edge bkg
        nb=max(3,len(cnt)//8); bkg=float(np.median(np.r_[cnt[:nb],cnt[-nb:]])); sig_old=np.clip(cnt-bkg,0,None)
        # quadratic outer 25%
        outer=(c<edges[0]+0.25*(edges[-1]-edges[0]))|(c>edges[-1]-0.25*(edges[-1]-edges[0]))
        bg=np.polyval(np.polyfit(c[outer],cnt[outer],2),c); sig_quad=np.clip(cnt-bg,0,None)
        if sig_old.sum()<=0 or sig_quad.sum()<=0: continue
        def fracs(sig):
            out=[]
            for cc in C:
                d=cc*sigma; inside=(c>=mu-d)&(c<=mu+d); out.append(float(sig[inside].sum()/sig.sum()))
            return out
        fo=fracs(sig_old); fq=fracs(sig_quad)
        ok_old=all(0<x<=1 for x in fo) and all(b>a for a,b in zip(fo,fo[1:])) and 0.45<fo[1]<0.85 and fo[2]<=0.995
        ok_q=all(0<x<=1 for x in fq) and all(b>a for a,b in zip(fq,fq[1:])) and 0.45<fq[1]<0.85 and fq[2]<=0.995
        n_pass_old+=ok_old; n_pass_quad+=ok_q
        if ok_q or ok_old:
            print(f"  {region} eta{s['abseta']} pt{s['apt']} n={int(s['n_window']):7d} sig_old={sig_old.sum():9.0f} sig_quad={sig_quad.sum():9.0f} old={ok_old} quad={ok_q} f1q={fq[1]:.3f} f2q={fq[2]:.3f}")
    print('  usable',n_usable,'pass_old',n_pass_old,'pass_quad',n_pass_quad)

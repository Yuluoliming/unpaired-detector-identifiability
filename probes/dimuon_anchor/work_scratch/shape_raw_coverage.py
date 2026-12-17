import json, numpy as np
from pathlib import Path
summ=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json').read_text())
hz=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz')
ETA=np.array([0.0,0.6,1.2,1.8,2.4]); PT=np.array([3.5,5.0,8.0,15.0,40.0,200.0])
C=(0.5,1.0,1.5,2.0,3.0,5.0,8.0)
def binf(v,e,n): return int(np.clip(np.searchsorted(e,v,side='right')-1,0,n-1))
for region in ('jpsi','psi2s','ups1s'):
    h=hz['h_'+region]; edges=hz['m_edges_'+region]; c=0.5*(edges[:-1]+edges[1:])
    rows=[]
    for s in summ['regions'][region]['slices']:
        if not s.get('usable'): continue
        f=s.get('fit') or {}
        if 'sigma' not in f: continue
        sigma=float(f['sigma']); mu=float(f['mu'])
        ie=binf(0.5*(s['abseta'][0]+s['abseta'][1]),ETA,4); ip=binf(0.5*(s['apt'][0]+s['apt'][1]),PT,5)
        cnt=h[:,ie,ip].astype(float)
        outer=(c<edges[0]+0.25*(edges[-1]-edges[0]))|(c>edges[-1]-0.25*(edges[-1]-edges[0]))
        bg=np.polyval(np.polyfit(c[outer],cnt[outer],2),c); bg=np.clip(bg,0,None)
        n_sig=cnt.sum()-bg.sum()
        if n_sig<=0: continue
        exp=bg.copy(); exp*=0 # not used
        frac=[]
        for cc in C:
            d=cc*sigma; inside=(c>=mu-d)&(c<=mu+d); frac.append(float(cnt[inside].sum()/cnt.sum()))
        mono=all(b>=a for a,b in zip(frac,frac[1:]))
        rows.append((s['abseta'],s['apt'],int(s['n_window']),n_sig/bg.sum(),frac[1],frac[2],mono))
    print('\n',region,'cells',len(rows))
    print('  n_sig/bkg range',min(r[3] for r in rows),max(r[3] for r in rows))
    print('  f1 range',min(r[4] for r in rows),max(r[4] for r in rows),'f2 range',min(r[5] for r in rows),max(r[5] for r in rows),'mono',sum(r[6] for r in rows),'/',len(rows))
    for r in rows: print('   ',r[0],r[1],'n',r[2],'S/B',round(r[3],2),'f1',round(r[4],3),'f2',round(r[5],3),'mono',r[6])

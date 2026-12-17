
import json, numpy as np

def fwhm_mix(sig, mu, w):
    s=np.asarray(sig,float); m=np.asarray(mu,float); w=np.asarray(w,float); w=w/w.sum()
    lo=m.min()-6*s.max(); hi=m.max()+6*s.max()
    grid=np.linspace(lo,hi,400001)
    pdf=np.sum(w[:,None]*np.exp(-0.5*((grid[None,:]-m[:,None])/s[:,None])**2),axis=0)
    half=pdf.max()/2; idx=np.where(pdf>=half)[0]
    return grid[idx[-1]]-grid[idx[0]]

for f in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary_train.json']:
    d=json.load(open(f)); cells=[s for s in d['regions']['jpsi']['slices'] if s['usable']]
    low=[c for c in cells if c['abseta'][1]<=1.8 and c['apt'][0]<40]
    print('=====',f,'n12=',len(low))
    sig=np.array([c['fit']['sigma'] for c in low])*1000
    mu=np.array([c['fit']['mu'] for c in low])*1000
    W={'yield':np.array([c['fit']['yield_events'] for c in low]),
       'n_window':np.array([c['n_window'] for c in low]),
       'sideband':np.array([c['sideband']['signal_yield'] for c in low]),
       'equal':np.ones(len(low))}
    for k,w in W.items():
        ww=w/w.sum()
        print(f'  {k:9s} mean-sig={np.sum(ww*sig):6.2f}  2.355<sig>={2.355*np.sum(ww*sig):6.2f}  '
              f'2.355rms={2.355*np.sqrt(np.sum(ww*sig**2)):6.2f}  mix-FWHM={fwhm_mix(sig,mu,w):6.2f}')
    print('  sig:', np.round(sig,1).tolist())

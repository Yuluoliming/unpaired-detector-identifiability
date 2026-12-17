
import json, numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
cells=[s for s in d['regions']['jpsi']['slices'] if s['usable']]
ETA=[0,0.6,1.2,1.8,2.4]; PT=[3.5,5,8,15,40,200]
def idx(x):
    ec=0.5*(x['abseta'][0]+x['abseta'][1]); pc=0.5*(x['apt'][0]+x['apt'][1])
    return int(np.clip(np.searchsorted(ETA,ec,side='right')-1,0,3)), int(np.clip(np.searchsorted(PT,pc,side='right')-1,0,4))
def W(x,k):
    if k=='equal': return 1.0
    if k=='yield_events': return float(x['fit']['yield_events'])
    return float(x[k])
sets={'train12':[x for x in cells if idx(x)[1] in (1,2,3)],
      'etaLT1p8':[x for x in cells if x['abseta'][1]<=1.8 and x['apt'][0]<40],
      'all19':cells}
M0=3.0969
def mix(xs,wkey,pin,norm):
    g=np.linspace(M0-0.09,M0+0.09,180001); h=np.zeros_like(g)
    for x in xs:
        s=float(x['fit']['sigma']); m=M0 if pin else float(x['fit']['mu'])
        a=W(x,wkey)*(1.0/(s*np.sqrt(2*np.pi)) if norm else 1.0)
        h+=a*np.exp(-0.5*((g-m)/s)**2)
    half=0.5*h.max(); i=np.where(h>=half)[0]
    lo=(g[i[0]-1]+g[i[0]])/2; hi=(g[i[-1]]+g[i[-1]+1])/2
    return (hi-lo)*1e3
for nm,xs in sets.items():
    for wk in ('yield_events','n_window','equal'):
        print('%-9s %-12s density(free)=%6.2f density(pin)=%6.2f peak(free)=%6.2f peak(pin)=%6.2f'%(
            nm,wk,mix(xs,wk,False,True),mix(xs,wk,True,True),mix(xs,wk,False,False),mix(xs,wk,True,False)))
print('n cells', len(cells), 'train12', len(sets['train12']))

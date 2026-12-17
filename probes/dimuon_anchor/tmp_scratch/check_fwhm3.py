
import json, numpy as np

d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
cells=[s for s in d['regions']['jpsi']['slices'] if s['usable']]
ETA=[0,0.6,1.2,1.8,2.4]; PT=[3.5,5,8,15,40,200]
def idx(x):
    ec=0.5*(x['abseta'][0]+x['abseta'][1]); pc=0.5*(x['apt'][0]+x['apt'][1])
    return int(np.clip(np.searchsorted(ETA,ec,side='right')-1,0,3)), int(np.clip(np.searchsorted(PT,pc,side='right')-1,0,4))

def W(x,k):
    if k=='equal': return 1.0
    if k in x['fit']: return float(x['fit'][k])
    if k in x: return float(x[k])
    raise KeyError(k)

sets = {
 'A_pT5-40_allEta': [x for x in cells if idx(x)[1] in (1,2,3)],
 'B_etaLT1.8_pTLT40': [x for x in cells if x['abseta'][1]<=1.8 and x['apt'][0]<40],
 'C_all': cells,
}
def mixfwhm(xs, wkey, pin):
    lo,hi=3.0969-0.060,3.0969+0.060
    bins=np.linspace(lo,hi,24001); c=0.5*(bins[1:]+bins[:-1])
    h=np.zeros_like(c)
    for x in xs:
        s=x['fit']['sigma']; m=3.0969 if pin else x['fit']['mu']
        h+=W(x,wkey)*np.exp(-0.5*((c-m)/s)**2)
    half=h.max()/2; i=np.where(h>=half)[0]
    return (c[i[-1]]-c[i[0]])*1000

for name,xs in sets.items():
    print(f'== {name}: n={len(xs)}')
    sig=np.array([x['fit']['sigma']*1000 for x in xs])
    for wkey in ['yield_events','n_window','equal']:
        w=np.array([W(x,wkey) for x in xs])
        print(f'   {wkey:12s} mix(pin)={mixfwhm(xs,wkey,True):7.2f}  mix(free)={mixfwhm(xs,wkey,False):7.2f}  2.355*<sig>={2.355*np.average(sig,weights=w):7.2f}')

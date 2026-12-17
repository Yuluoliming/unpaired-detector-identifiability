
import json, math
import numpy as np
R='.'
a = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))['regions']['jpsi']
meas = {}
for s in a['slices']:
    ie = [0,.6,1.2,1.8].index(s['abseta'][0]); ip = [3.5,5,8,15,40].index(s['apt'][0])
    f = s['fit']
    meas[(ie,ip)] = (f['sigma'], f['sigma_err'], s['usable'], f['yield_events'], s['n_window'], f['mu'])
def fwhm(cs, wkey):
    xs = np.linspace(2.9, 3.3, 16001); ys = np.zeros_like(xs)
    for k in cs:
        s,_,_,y,nw,mu = meas[k]
        W = y if wkey=='yield' else nw
        ys += W/(s*math.sqrt(2*math.pi))*np.exp(-.5*((xs-mu)/s)**2)
    i = np.where(ys >= ys.max()/2)[0]
    return 1e3*(xs[i[-1]]-xs[i[0]])
us19 = [k for k,v in meas.items() if v[2]]
tr12 = [k for k in us19 if k[1] in (1,2,3)]
print('n usable', len(us19), 'n tr12', len(tr12))
for nm,cs in (('19 usable',us19),('12 training',tr12)):
    for wk in ('yield','n_window'):
        print('  %-12s weight %-9s: FWHM %6.1f MeV' % (nm, wk, fwhm(cs,wk)))
print('  0.965*19yield =', round(0.965*fwhm(us19,'yield'),1))

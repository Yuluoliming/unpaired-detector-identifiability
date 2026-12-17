import sys, traceback, numpy as np
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/src')
from otus_fastsim.anchors import fit as fitmod
from otus_fastsim.anchors.fit import WINDOWS, bin_centers
lo,hi,bw=WINDOWS['ups']; nb=int(round((hi-lo)/bw)); x=bin_centers(lo,hi,bw)
c=np.zeros(nb); c2=np.zeros(nb)
idx=(x>9.3)&(x<9.6); c[idx]=100*np.exp(-0.5*((x[idx]-9.4603)/0.09)**2)+10; c2[idx]=c[idx]
i0=int(round((9.10-lo)/bw)); i1=int(round((9.86-lo)/bw))
try:
    r=fitmod.fit_weighted_sim(c[i0:i1], c2[i0:i1], 'ups1s', alpha=1.3818, n=29.85, background='quadratic', sigma0=0.09)
    print('ok', r.params, r.chi2_ndf)
except Exception:
    traceback.print_exc()
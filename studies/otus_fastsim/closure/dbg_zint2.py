import json,sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/src')
from otus_fastsim.anchors.fit import VoigtFixedWidth, ExponentialBackground, WINDOWS, bin_centers, NATURAL_WIDTH, fit_poisson_data
d=np.load('D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz'); hist=d['hist_z']; ed=d['edges_z']
print('hist shape',hist.shape,'edges len',len(ed),'sum',hist[3].sum())
i=np.argmax(hist[3]); print('argmax bin',i,'edge',ed[i],ed[i+1],'count',hist[3][i])
lo,hi,bw=WINDOWS['z']; x=bin_centers(lo,hi,bw); print('x first,last',x[0],x[-1],'n',x.size)
r=fit_poisson_data(hist[3],'z',background='exponential')
print('refit params',r.params,'chi2_ndf',r.chi2_ndf,'yields',r.yields)
p=dict(zip(['A','mu','sigma','b0','b1'],r.params))
x0=float(np.mean(x)); sh=VoigtFixedWidth(0.5*NATURAL_WIDTH['z']); bk=ExponentialBackground(x0)
mod=p['A']*sh(x,p['mu'],p['sigma'])+bk(x,p['b0'],p['b1'])
print('mod sum*bw %.0f sig %.0f bg %.0f'%(mod.sum()*bw,(p['A']*sh(x,p['mu'],p['sigma'])).sum()*bw,bk(x,p['b0'],p['b1']).sum()*bw))
print('mod at argmax %.1f data %.1f'%(mod[i],hist[3][i]))
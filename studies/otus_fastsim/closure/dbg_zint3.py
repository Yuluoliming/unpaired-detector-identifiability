import json,sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/src')
from otus_fastsim.anchors.fit import VoigtFixedWidth, ExponentialBackground, WINDOWS, bin_centers, NATURAL_WIDTH
d=np.load('D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz'); hist=d['hist_z']
lo,hi,bw=WINDOWS['z']; x=bin_centers(lo,hi,bw); x0=float(np.mean(x))
u4=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json',encoding='utf-8')); p=u4['cells']['e0_p3']['nominal']['params']
sh=VoigtFixedWidth(0.5*NATURAL_WIDTH['z']); bk=ExponentialBackground(x0)
mod=p['A']*sh(x,p['mu'],p['sigma'])+bk(x,p['b0'],p['b1'])
for xx in (70.5,75,80,85,89.5,92,95,100,105,109.5):
    i=int(round((xx-lo)/bw)); print('x %.1f data %.1f model %.1f  bg %.1f'%(x[i],hist[3][i],mod[i],bk(x,p['b0'],p['b1'])[i]))
print('sum model',mod.sum(),'sum data',hist[3].sum())
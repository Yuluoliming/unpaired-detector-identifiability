import json,sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/src')
from otus_fastsim.anchors.fit import VoigtFixedWidth, ExponentialBackground, WINDOWS, bin_centers, NATURAL_WIDTH
d=np.load('D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz'); hist=d['hist_z']; ed=d['edges_z']
u4=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json',encoding='utf-8'))
p=u4['cells']['e0_p3']['nominal']['params']; print(p)
lo,hi,bw=WINDOWS['z']; x=bin_centers(lo,hi,bw); x0=float(np.mean(x))
sh=VoigtFixedWidth(0.5*NATURAL_WIDTH['z']); bk=ExponentialBackground(x0)
model=p['A']*sh(x,p['mu'],p['sigma'])+bk(x,p['b0'],p['b1'])
print('model sum*bw %.0f  data sum %.0f'%(model.sum()*bw, hist[3].sum()))
print('sig sum %.0f bg sum %.0f'%((p['A']*sh(x,p['mu'],p['sigma'])).sum()*bw, bk(x,p['b0'],p['b1']).sum()*bw))
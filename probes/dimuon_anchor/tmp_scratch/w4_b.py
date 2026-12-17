import numpy as np,sys,json
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/width_estimators')
import common as C
z=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w4_samesign_template.npz')
c=z['centers']; os=z['os_total']; ss=z['ss_total']
inwin=np.abs(c-C.M0)<=0.15
side=(np.abs(c-C.M0)>0.06)&inwin
scale=os[side].sum()/ss[side].sum()
B=scale*ss
k=np.argmax(os[inwin]); idx=np.flatnonzero(inwin)[k]
print('scale',scale,'peak os',os[idx],'ss',ss[idx],'B',B[idx],'H',os[idx]-B[idx],'b_peak',B[idx]/(os[idx]-B[idx]))
print('b at M0',scale*ss[np.argmin(abs(c-C.M0))]/(os[np.argmin(abs(c-C.M0))]-scale*ss[np.argmin(abs(c-C.M0))]))
# implied B/S from scale
print('B/S peak',B[idx]/(os[idx]-B[idx]))
print('SS/OS side',ss[side].sum()/os[side].sum())

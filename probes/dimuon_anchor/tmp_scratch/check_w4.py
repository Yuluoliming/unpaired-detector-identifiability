import numpy as np,sys
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/width_estimators')
import common as C
z=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w4_samesign_template.npz')
for k in z.files: print(k,z[k].shape,z[k].dtype)
print('ss total',z['ss_total'].sum(),'os total',z['os_total'].sum())
print('ss side',z['ss_total'][np.abs(z['centers']-C.M0)>0.06].sum())
w3=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w3_cellwise_estimatorA.npz')
for k in w3.files: print('w3',k,w3[k].shape)

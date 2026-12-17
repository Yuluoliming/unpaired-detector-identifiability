import sys,json,numpy as np
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/width_estimators')
import common as C
m=C.load_single_shard_window()
print('n',m.size,m.min(),m.max())
for nb,lo,hi in [(300,C.M0-0.15,C.M0+0.15),(600,C.M0-0.15,C.M0+0.15),(1000,C.M0-0.25,C.M0+0.25)]:
    h,e,c=C.hist1d(m,lo,hi,nb)
    print(nb, C.fwhm(h,c)*1000)
j=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w1_global_model_fits.json'))
print(j['raw_hist_fwhm'])
print(json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w4_samesign_template.json'))['single_shard_os'])

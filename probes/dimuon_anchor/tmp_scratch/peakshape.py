import sys,numpy as np
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/width_estimators')
import common as C
m=C.load_single_shard_window()
for nb in (120,600,1200,2400):
    h,e,c=C.hist1d(m,C.M0-0.15,C.M0+0.15,nb)
    k=int(np.argmax(h)); half=h[k]/2
    jl=np.where(h[:k+1]<half)[0][-1]; jr=k+np.where(h[k:]<half)[0][0]
    print('nb',nb,'max',h[k],'c',c[k],'half',half,'left',c[jl],h[jl],'right',c[jr],h[jr])
    if nb==2400:
        for i in range(k-6,k+7): print(round(c[i],4),int(h[i]))

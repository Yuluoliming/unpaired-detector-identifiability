
import numpy as np
z = np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/diag_ups_nominal.npz', allow_pickle=True)
hold=[]
for mb in range(50, 1200, 50):
    try:
        a=np.ones(mb*1024*1024//8, dtype=np.float64); a[0]=2.0
        hold.append(a)
        print('ok cumulative', mb, 'MB')
    except MemoryError as e:
        print('FAIL at extra', mb, 'MB:', e); break
print('held', len(hold)*50, 'MB')


import numpy as np, sys, os
for mb in (27, 100, 300, 800):
    try:
        a = np.zeros(mb*1024*1024//8, dtype=np.float64)
        a[:] = 1.0
        print('ok', mb, 'MB', a.sum()>0)
        del a
    except MemoryError as e:
        print('FAIL', mb, 'MB', e)
print('maxrss_mb', 0)

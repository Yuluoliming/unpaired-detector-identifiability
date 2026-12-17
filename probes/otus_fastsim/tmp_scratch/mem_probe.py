import numpy as np, sys
for gb in (0.4,1,2,4,8):
    n=int(gb*1e9/8)
    try:
        a=np.ones(n,dtype=np.float64); a[::1024]=2.0
        print(f"alloc {gb} GB ok sum={a[::100000000].sum():.1f}", flush=True)
        del a
    except MemoryError as e:
        print(f"alloc {gb} GB MemoryError", flush=True)

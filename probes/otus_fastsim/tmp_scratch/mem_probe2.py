import numpy as np
bufs=[]
for i in range(8):
    try:
        a=np.ones(int(1e9/8),dtype=np.float64); a[::1024]=i
        bufs.append(a)
        print(f"retained {(i+1)} GB ok", flush=True)
    except MemoryError:
        print(f"MemoryError at {(i+1)} GB retained", flush=True); break

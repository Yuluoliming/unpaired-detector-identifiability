import sys
import numpy as np
sys.path.insert(0, r"scripts_bench")
import bench_common as bc
b = bc.load_block("jpsi", 2)
t = b["truth"]
stable = bc.mass_of(t)
p4 = t[:,0:4]+t[:,4:8]
direct = np.sqrt(np.maximum(p4[:,3]**2-(p4[:,0]**2+p4[:,1]**2+p4[:,2]**2),0))
gap = np.abs(stable-direct)
idx = np.argsort(gap)[-5:]
print("gap percentiles [MeV]", np.percentile(gap*1e3,[50,90,99,100]))
for i in idx:
    print("event",i,"gap MeV",gap[i]*1e3,"stable",stable[i],"direct",direct[i])
    print("  truth:",t[i])
    print("  p:",np.linalg.norm(t[i,0:3]),np.linalg.norm(t[i,4:7]),"E:",t[i,3],t[i,7])

import sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
sys.path.insert(0, str(ROOT / "code"))
from ml import fisher_rank as fr
from measure_anchor import ETA_EDGES, PT_EDGES
cell=(ETA_EDGES[0],ETA_EDGES[1],PT_EDGES[4],PT_EDGES[5])
t=fr.cell_truth(fr.M0-0.15,fr.M0+0.15,cell)
print("n",t["tpt"].size)
for frac in (0.05,0.1,0.2,0.5,1.0,2.0):
    h=fr.THETA0[1]*frac
    vals=[]
    for seed in (5,6,7,8):
        tp=fr.THETA0.copy(); tp[1]+=h
        tm=fr.THETA0.copy(); tm[1]-=h
        vals.append((fr.predict_width_per_event(t,tp,seed=seed)-fr.predict_width_per_event(t,tm,seed=seed))/(2*h))
    print("frac",frac,"Jb",np.mean(vals),"std",np.std(vals))
for b in (2.5e-4,3.0e-4,3.3e-4,3.6e-4,4.0e-4,5.0e-4):
    th=fr.THETA0.copy(); th[1]=b
    print("b",b,"w",fr.predict_width_per_event(t,th,seed=5)*1000)

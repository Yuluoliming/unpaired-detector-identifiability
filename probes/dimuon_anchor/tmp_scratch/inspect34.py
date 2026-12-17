
import sys, json
from pathlib import Path
import numpy as np
ROOT=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
sys.path.insert(0,str(ROOT/"code"))
import importlib.util
spec=importlib.util.spec_from_file_location("vh",ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py")
vh=importlib.util.module_from_spec(spec); spec.loader.exec_module(vh)
z=np.load(ROOT/"D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz")
h=z["h_jpsi"]; e=z["m_edges_jpsi"]; c=0.5*(e[:-1]+e[1:]); m0=vh.RESONANCES["jpsi"].mass
hd=h[:,3,4].astype(float)
print("n",hd.sum(),"max",hd.max(),"argmax",c[np.argmax(hd)])
for lo,hi in [(3.0,3.2),(3.05,3.15),(2.9,3.3)]:
    m=(c>=lo)&(c<hi); print(lo,hi,"counts",hd[m].sum(),"peak",hd[m].max())
fd=vh.fit_peak(hd,c,2.60,3.55,m0)
print("fit",fd)
for ie in [0,1,2,3]:
    hd=h[:,ie,4].astype(float); fd=vh.fit_peak(hd,c,2.60,3.55,m0)
    print("ie",ie,"n",hd.sum(),"max",hd.max(),"sigma",None if fd is None else fd["sigma"]*1000,"A",None if fd is None else fd["A"],"chi2",None if fd is None else fd.get("chi2"))

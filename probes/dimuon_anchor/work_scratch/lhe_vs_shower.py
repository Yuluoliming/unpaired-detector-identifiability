import numpy as np, gzip, pathlib

lhe = pathlib.Path("/tmp/z_mg5_events.lhe")
for cand in (lhe, pathlib.Path("C:/Users/AhrixMarin/AppData/Local/Temp/z_mg5_events.lhe")):
    pass

import subprocess, sys
# the LHE lives inside WSL; read it through wsl cat piped to python? simpler: ask WSL
code = r'''
import numpy as np
masses=[]
with open("/tmp/z_mg5_events.lhe") as f:
    in_ev=False; mus=[]
    for line in f:
        if line.startswith("<event>"):
            in_ev=True; mus=[]; continue
        if line.startswith("</event>"):
            if len(mus)==2:
                (px1,py1,pz1,e1),(px2,py2,pz2,e2)=mus
                m2=(e1+e2)**2-(px1+px2)**2-(py1+py2)**2-(pz1+pz2)**2
                if m2>0: masses.append(m2**0.5)
            in_ev=False; continue
        if in_ev:
            p=line.split()
            if len(p)>=10 and abs(int(p[0]))==13:
                mus.append((float(p[6]),float(p[7]),float(p[8]),float(p[9])))
a=np.array(masses)
print("LHE (parton level, BEFORE shower): n=%d median=%.4f mean=%.4f"%(len(a),np.median(a),a.mean()))
print("  16/50/84 pct: %.3f / %.3f / %.3f"%(np.percentile(a,16),np.median(a),np.percentile(a,84)))
'''
open("/tmp/measure_lhe.py","w").write(code)
print(subprocess.run(["wsl","-e","bash","-lc","python3 /tmp/measure_lhe.py"],capture_output=True,text=True).stdout)
csv = pathlib.Path("D:/otus_program_data/dimuon_anchor/zpriors/mg5_pythia_z.csv")
if csv.exists():
    m = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=1)
    print("CSV (AFTER Pythia shower)          : n=%d median=%.4f mean=%.4f"%(m.size,np.median(m),m.mean()))
    print("  16/50/84 pct: %.3f / %.3f / %.3f"%(np.percentile(m,16),np.median(m),np.percentile(m,84)))

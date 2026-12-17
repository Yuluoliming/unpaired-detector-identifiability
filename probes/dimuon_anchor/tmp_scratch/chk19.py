
import json
from pathlib import Path
ROOT=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
a=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json").read_text())
print(len(a["cells"]))
for c in a["cells"]:
    if c["ipt"]==4: print(c["ieta"],c["ipt"],c["w_analytic_MeV"],c["J_analytic"],c.get("err_meas_pct"))
s=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_highpt_seed40/summary.json").read_text())
print("seeds",s["n_seeds"],"elapsed",s["elapsed_s"])
for r in s["results"][:2]:
    print(r["seed"], [(x["ieta"],x["ipt"],round(x["ratio"],4),round(x["dev"],4)) for x in r["rows"]], r["gated"])
import numpy as np
allr=[]
for r in s["results"]:
    for x in r["rows"]:
        allr.append((x["ieta"],x["sigma_data_MeV"],x["sigma_sim_MeV"],x["ratio"]))
for ie in range(3):
    v=[t[3] for t in allr if t[0]==ie]
    print("ieta",ie,"n",len(v),"mean",round(float(np.mean(v)),4),"std",round(float(np.std(v,ddof=1)),4),"min",round(min(v),4),"max",round(max(v),4))

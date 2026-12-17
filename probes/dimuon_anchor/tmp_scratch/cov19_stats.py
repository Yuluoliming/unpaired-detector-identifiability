
import json,numpy as np
from pathlib import Path
d=json.loads(Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\results\ml\seed40_covariance_19cell.json").read_text())
pc=[c for c in d["per_cell"] if c["available"]]
s=np.array([c["std_pct"] for c in pc]); q=np.array([c["quoted_err_pct"] for c in pc])
print("n",len(s),"median std",np.median(s),"min",s.min(),"max",s.max())
print("median scatter/quoted",np.median(s/q),"min", (s/q).min(),"max",(s/q).max())
print("median quoted",np.median(q))
# 16 lowpt
pc16=[c for c in pc if c["ipt"]!=4]
s16=np.array([c["std_pct"] for c in pc16]);
print("16 median",np.median(s16))
# per-cell values
for c in pc: print(c["ieta"],c["ipt"],"std %.2f"%c["std_pct"],"q %.3f"%c["quoted_err_pct"],"ratio %.1f"%(c["std_pct"]/c["quoted_err_pct"]),"pass",c["pass_count"])

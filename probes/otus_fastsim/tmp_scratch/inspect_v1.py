
import json, os, time
from pathlib import Path
p = Path("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/golden_values.json")
st = p.stat()
print("mtime", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)), "size", st.st_size)
d = json.loads(p.read_text(encoding="utf-8"))
print("top keys", list(d.keys()))
print("n_rows", d.get("n_rows"))
print("dataset", d.get("dataset"), "generated_by", d.get("generated_by"))
rk = d["r_k"]
print("r_k keys", list(rk.keys()))
print("definition", rk.get("definition"), "sample", rk.get("sample"))
sa = rk.get("samples")
print("samples type", type(sa))
if isinstance(sa, dict):
    print("samples keys", list(sa.keys())[:10])
    k = list(sa.keys())[0]
    print("first sample entry keys", type(sa[k]), list(sa[k].keys())[:10] if isinstance(sa[k], dict) else sa[k])
elif isinstance(sa, list):
    print("len", len(sa), "first", sa[0] if sa else None)
print("grid", json.dumps(d.get("grid"), indent=0)[:800])
for sub in sorted(p.parent.iterdir()):
    print(" ", sub.name, sub.stat().st_size, time.strftime("%H:%M:%S", time.localtime(sub.stat().st_mtime)))

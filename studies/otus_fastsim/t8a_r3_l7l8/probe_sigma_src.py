import json, sys
sys.stdout.reconfigure(encoding="utf-8")
def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)
v2 = load(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json")
print("V2 top keys:", list(v2))
print("V2 states:", {k: {kk: vv for kk, vv in v.items() if kk != "cells"} for k, v in v2["states"].items()})
print("V2 data_tables keys:", list(v2["data_tables"]))
dt = v2["data_tables"]["jpsi"]
print("V2 dt.jpsi keys:", list(dt))
print("V2 dt.jpsi.cells type:", type(dt.get("cells")), (list(dt["cells"])[:4] if isinstance(dt.get("cells"), dict) else None))
if isinstance(dt.get("cells"), dict):
    k0 = list(dt["cells"])[0]
    print("V2 cell", k0, json.dumps(dt["cells"][k0], ensure_ascii=False)[:600])
u4 = load(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json")
print("U4 top keys:", list(u4))
print("U4 cells keys:", list(u4.get("cells", {})))
cj = u4.get("cells", {}).get("jpsi")
if cj:
    k0 = list(cj)[0]
    print("U4 jpsi cell", k0, json.dumps(cj[k0], ensure_ascii=False)[:600])
print("U4 shape jpsi:", list(load(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_shape_jpsi.json")))

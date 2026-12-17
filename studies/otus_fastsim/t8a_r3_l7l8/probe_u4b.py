import json, sys
sys.stdout.reconfigure(encoding="utf-8")
v2=json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r\V2_alpha_n.json",encoding="utf-8"))
print("V2 top:", list(v2.keys()))
print("data_tables keys:", list(v2["data_tables"].keys()))
for st in ("jpsi","psi2s"):
    c=v2["data_tables"][st]["cells"]
    print(st, "n cells", len(c), "first:", list(c.items())[0])
u4=json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_anchor_fits.json",encoding="utf-8"))
u=u4["cells"]["ups1s"]
print("U4 ups1s type", type(u), "keys", list(u.keys())[:5] if isinstance(u,dict) else "")
if isinstance(u,dict):
    k0=list(u.keys())[0]; print("  sample", k0, json.dumps(u[k0])[:400])

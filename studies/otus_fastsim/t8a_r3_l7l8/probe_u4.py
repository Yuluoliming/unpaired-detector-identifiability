import json, sys
sys.stdout.reconfigure(encoding="utf-8")
p=r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_anchor_fits.json"
d=json.load(open(p,encoding="utf-8"))
print("top keys:", list(d.keys()))
c=d.get("cells")
print("cells type:", type(c), "keys:", list(c.keys())[:10] if isinstance(c,dict) else None)
if isinstance(c,dict):
    for k in list(c.keys())[:6]:
        v=c[k]
        print("--", k, type(v), (list(v.keys())[:8] if isinstance(v,dict) else ""))
        if isinstance(v,dict):
            for kk,vv in list(v.items())[:2]:
                print("   ", kk, (list(vv.keys()) if isinstance(vv,dict) else type(vv)))

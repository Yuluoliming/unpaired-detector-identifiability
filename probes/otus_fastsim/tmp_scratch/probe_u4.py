
import json, csv, io
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4\E1_fit_data.json"
d = json.load(open(p, encoding="utf-8"))
def walk(o, pre="", depth=0, maxd=3):
    if depth > maxd: return
    if isinstance(o, dict):
        ks = list(o)[:12]
        print(pre, "dict keys:", ks, "n=", len(o))
        for k in ks[:2]:
            walk(o[k], pre + "/" + str(k), depth+1, maxd)
    elif isinstance(o, list):
        print(pre, "list n=", len(o), type(o[0]).__name__ if o else "")
        if o and isinstance(o[0], dict):
            print(pre, "  item keys:", list(o[0])[:20])
            for k in list(o[0])[:3]:
                print(pre, "  ", k, "=", repr(o[0][k])[:120])
    else:
        print(pre, type(o).__name__, repr(o)[:120])
walk(d)
print("=== upstream csv head")
print(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\tables\anchors_jpsi_v1.csv", encoding="utf-8").read()[:900])
print("=== upstream summary.json top")
s = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json", encoding="utf-8"))
walk(s, "S", 0, 2)

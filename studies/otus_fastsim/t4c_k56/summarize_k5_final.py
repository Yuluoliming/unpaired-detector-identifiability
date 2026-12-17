# -*- coding: utf-8 -*-
import json, os, math
from collections import Counter

K5 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4c", "K5_crosscheck.json")
with open(K5, encoding="utf-8") as f:
    k5 = json.load(f)

def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)
def fmt(x, n=6):
    return "null" if x is None else ("%.*g" % (n, x))

print("K5_TOP", sorted(k5.keys()))
print("K5_SIZE", os.path.getsize(K5), "status", k5.get("status"), "variant", k5.get("variant"))
print("verdict", json.dumps(k5.get("verdict"), ensure_ascii=False)[:6000])
print("kinematics type", type(k5.get("kinematics")).__name__)
print("peaks type", type(k5.get("peaks")).__name__)
if isinstance(k5.get("kinematics"), dict):
    print("kinematics keys", list(k5["kinematics"].keys()))
elif isinstance(k5.get("kinematics"), list):
    print("kinematics len", len(k5["kinematics"]), "first keys", list(k5["kinematics"][0].keys()) if k5["kinematics"] else None)
peaks = k5.get("peaks")
if isinstance(peaks, dict):
    iterp = [(st, pk) for st, pk in peaks.items()]
elif isinstance(peaks, list):
    iterp = [(pk.get("state"), pk) for pk in peaks]
else:
    iterp = []
print("states", [st for st, _ in iterp])
for st, pk in iterp:
    print("\n--- K5 peaks", st, "keys", sorted(pk.keys()))
    print("status", pk.get("status"), "n_cells", len(pk.get("cells", [])))
    for side, sm in pk.get("summary", {}).items():
        print("side", side, "summary", json.dumps(sm, ensure_ascii=False)[:3000])
    rows=[]
    for c in pk.get("cells", []):
        for side in ("noFSR","FSR"):
            for model in ("modelA","modelB"):
                for q in ("mu","sigma"):
                    d = c.get(side, {}).get(model, {}).get(q, {})
                    p = d.get("pull") if isinstance(d, dict) else None
                    if finite(p):
                        rows.append((abs(p), p, c.get("label"), side, model, q,
                                     d.get("unbiased",{}).get("value") if isinstance(d.get("unbiased"),dict) else None,
                                     d.get("biased",{}).get("value") if isinstance(d.get("biased"),dict) else None,
                                     d.get("unbiased",{}).get("err") if isinstance(d.get("unbiased"),dict) else None,
                                     d.get("biased",{}).get("err") if isinstance(d.get("biased"),dict) else None))
    rows.sort(reverse=True)
    print("top pulls")
    for row in rows[:30]:
        print(row)
    print("n_measured",len(rows))
    g4rows=[]
    for c in pk.get("cells", []):
        if c.get("g4_status") == "ok":
            g4rows.append((c.get("label"), {side:[(m,q,c.get(side,{}).get(m,{}).get(q,{}).get("pull")) for m in ("modelA","modelB") for q in ("mu","sigma") if finite(c.get(side,{}).get(m,{}).get(q,{}).get("pull"))] for side in ("noFSR","FSR")}))
    print("g4_ok_cells", g4rows)
    # print cell status for all 20
    for c in pk.get("cells", []):
        print("CELL", c.get("label"), "g4", c.get("g4_status"), "status", c.get("status"), "n_eff", c.get("n_eff_noFSR"), c.get("n_eff_FSR"))

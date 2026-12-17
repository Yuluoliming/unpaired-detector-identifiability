
import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json"
s = json.load(open(p, encoding="utf-8"))
for k in ("z", "ups1s", "psi2s"):
    print("===", k, "inclusive keys:", list(s["regions"][k]["inclusive"]))
    for i, sl in enumerate(s["regions"][k]["slices"]):
        f = sl.get("fit") or {}
        print(f"{i:2d} eta {sl['abseta']} pt {sl['apt']} n={sl['n_window']:.0f} mu={f.get('mu')} sig={f.get('sigma')} gam={f.get('gamma')} usable={sl.get('usable')}")

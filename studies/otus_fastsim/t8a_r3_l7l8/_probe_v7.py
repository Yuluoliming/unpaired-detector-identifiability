
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")
for state in ["jpsi","psi2s","ups1s"]:
    p = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify","T8a-r", "V7_closure_%s.json" % state)
    print("="*20, state, os.path.exists(p))
    if not os.path.exists(p): continue
    d = json.load(open(p,encoding="utf-8"))
    print("top keys:", list(d.keys()))
    for k,v in d.items():
        if isinstance(v,(str,int,float)):
            print("  ",k,"=",v)
    cases = d.get("cases", d)
    print("case keys:", list(cases.keys())[:40])

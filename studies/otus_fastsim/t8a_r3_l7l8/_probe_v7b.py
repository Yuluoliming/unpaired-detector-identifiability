
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")
def dump(obj, prefix="", depth=0, maxdepth=6):
    if depth>maxdepth: print(prefix+"..."); return
    if isinstance(obj, dict):
        for k,v in obj.items():
            if isinstance(v,(dict,list)):
                print(prefix+str(k)+": "+type(v).__name__+"["+(str(len(v)) if hasattr(v,'__len__') else '')+"]")
                dump(v, prefix+"  ", depth+1, maxdepth)
            else:
                s = repr(v)
                if len(s)>160: s = s[:160]+"..."
                print(prefix+str(k)+" = "+s)
    elif isinstance(obj, list):
        if obj and isinstance(obj[0],(dict,list)):
            dump(obj[0], prefix+"[0] ", depth+1, maxdepth)
        else:
            s = repr(obj[:6])
            print(prefix+s+(" ..." if len(obj)>6 else ""))
for state, case in [("jpsi","conia_jpsi_v7nominal"),("psi2s","conia_psi2s_v7nominal"),("ups1s","conia_ups1s_nos50")]:
    p = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify","T8a-r", "V7_closure_%s.json" % state)
    d = json.load(open(p,encoding="utf-8"))
    print("#"*30, state, case)
    dump(d["cases"][case])
    print("model:", json.dumps(d["model"])[:500])

import json
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_z_nominal.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_nominal.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_z_nofsr.json"]:
    d=json.load(open(f,encoding="utf-8"))
    print("=====",f)
    print("keys:", list(d.keys()))
    def show(x, pre="", depth=0):
        if isinstance(x, dict):
            for k,v in x.items():
                if isinstance(v,(dict,)) and depth<2:
                    print(" "*depth+pre+str(k)+"/")
                    show(v,"",depth+1)
                elif isinstance(v,list):
                    print(" "*depth+pre+str(k)+" [list %d] %s"%(len(v), str(v[:4])[:120]))
                else:
                    print(" "*depth+pre+str(k)+" = "+str(v)[:120])
        else:
            print(pre, str(x)[:200])
    show(d)

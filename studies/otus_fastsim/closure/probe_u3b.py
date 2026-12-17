import json
u3=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U3_kernel.json", encoding="utf-8"))
def sk(d, pre="", depth=0, maxd=2):
    if not isinstance(d, dict): return
    for k,v in d.items():
        if isinstance(v, dict) and depth<maxd:
            print(" "*depth+pre+str(k)+"/")
            sk(v, "", depth+1, maxd)
        elif isinstance(v, list):
            print(" "*depth+pre+str(k)+" [list len %d]"%len(v))
        else:
            s=str(v)
            print(" "*depth+pre+str(k)+" = "+(s[:100]))
sk(u3["resonances"]["jpsi"], depth=0, maxd=2)
print("---- criteria")
sk(u3["criteria"], maxd=2)
print("---- z")
print(json.dumps({k:u3["z"][k] for k in u3["z"] if k not in ("m_pre_hist","m_pre_sample")}, indent=1)[:1500])

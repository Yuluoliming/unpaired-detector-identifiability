import json
u3=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U3_kernel.json", encoding="utf-8"))
def walk(d, pre="", depth=0):
    if depth>1: return
    if isinstance(d, dict):
        for k,v in d.items():
            t = type(v).__name__
            print(" "*depth + f"{pre}{k}: {t}" + (f" = {v}" if not isinstance(v,(dict,list)) else ""))
            if isinstance(v,(dict,)) and depth<1: walk(v, "", depth+1)
print(json.dumps({k:type(v).__name__ for k,v in u3.items()}, indent=1))
for k in u3:
    print("==",k, type(u3[k]).__name__)
    if isinstance(u3[k], dict): print("   keys:", list(u3[k].keys())[:20])
    if isinstance(u3[k], list): print("   len:", len(u3[k]))
